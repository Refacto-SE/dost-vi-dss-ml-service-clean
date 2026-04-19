"""
Retrain service.

Responsibilities:
    1. Transform organizational features using the fitted OrganizationalFeatureBuilder.
    2. Embed raw aspect texts and reduce each embedding with fitted per-aspect PCA models.
    3. Flatten each record into an engineered CSV row.
    4. Append engineered rows to train.csv.
    5. Trigger training in-process through app.ml.training.main.
    6. Compress train.csv to train.zip to save disk space after training.
"""

import asyncio
import logging
import pickle
from pathlib import Path
from typing import Any, List

import numpy as np
import pandas as pd

from app.core.config import settings
from app.ml.features.builders.organizational import OrganizationalFeatureBuilder
from app.ml.nlp.pca import load_pca_model
from app.ml.training.main import ChampionChallengerResult
from app.ml.training.main import main as train_main
from app.ml.training.config.target_config import TargetConfig
from app.modules.retrain.schemas import TrainRecord
from app.modules.retrain.utils import unzip_csv, zip_csv

logger = logging.getLogger(__name__)

__all__ = ["append_to_csv", "trigger_training", "zip_train_csv"]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Aspect field name → CSV embedding column name
# Mirrors ASPECT_FIELDS in evaluation/constants.py
ASPECTS = settings.EXPECTED_ASPECTS

ASPECT_TEXT_KEYS = [f"{a}_aspect" for a in ASPECTS]  # feature field names
ASPECT_EMB_COLS = [f"{a}_bert_embeddings" for a in ASPECTS]  # CSV column names

# Payload label key → CSV target column name
LABEL_TO_TARGET: dict[str, str] = {f"{a}_aspect": f"target_{a}" for a in ASPECTS}

# Paths
TRAIN_CSV_PATH: Path = settings.csv_dir / "train.csv"
PROJECT_ROOT: Path = settings.project_root
ORG_BUILDER_PATH: Path = settings.trained_models_dir / "organizational_scaler.pkl"
PCA_MODELS_DIR: Path = settings.trained_models_dir / "pca_models"

ORG_FIELDS = settings.ORGANIZATIONAL_FEATURES

_org_builder: OrganizationalFeatureBuilder | None = None
_pca_models: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# BERT singleton (reuse the same instance as the /evaluate pipeline)
# ---------------------------------------------------------------------------


def _get_bert_service():
    """Return the shared BERTEmbeddingService singleton (lazy-loaded)."""
    from app.modules.evaluation.services.processors.bert_feature_extractor import (
        _get_bert_service as _eval_get_bert_service,
    )

    return _eval_get_bert_service()


def _get_org_builder() -> OrganizationalFeatureBuilder:
    """Load and cache the fitted organizational feature builder."""
    global _org_builder

    if _org_builder is None:
        if not ORG_BUILDER_PATH.exists():
            raise FileNotFoundError(
                f"Organizational scaler/builder not found at {ORG_BUILDER_PATH}. "
                "Run 'poetry run features' to generate it."
            )

        with open(ORG_BUILDER_PATH, "rb") as f:
            loaded = pickle.load(f)

        if not isinstance(loaded, OrganizationalFeatureBuilder):
            raise TypeError(
                "Loaded organizational builder has unexpected type "
                f"{type(loaded).__name__}. "
                "Re-run 'poetry run features' to regenerate organizational_scaler.pkl."
            )

        _org_builder = loaded
        logger.info("Loaded organizational feature builder from %s", ORG_BUILDER_PATH)

    return _org_builder


def _get_pca_models() -> dict[str, Any]:
    """Load and cache all fitted per-aspect PCA models."""
    global _pca_models

    if _pca_models is None:
        models: dict[str, Any] = {}
        for aspect in ASPECTS:
            pca_path = PCA_MODELS_DIR / f"{aspect}_pca.pkl"
            if not pca_path.exists():
                raise FileNotFoundError(
                    f"PCA model not found for aspect '{aspect}' at {pca_path}. "
                    "Run 'poetry run nlp-pca' to generate PCA model artifacts."
                )

            model = load_pca_model(pca_path)
            if model is None:
                raise FileNotFoundError(
                    f"Failed to load PCA model for aspect '{aspect}' from {pca_path}."
                )
            models[aspect] = model

        _pca_models = models
        logger.info("Loaded PCA models for %d aspect(s)", len(_pca_models))

    return _pca_models


# ---------------------------------------------------------------------------
# Record flattening
# ---------------------------------------------------------------------------


def _embed_and_engineer_record(record: TrainRecord) -> dict:
    """
    Convert a TrainRecord into a flat engineered CSV row dict.

    Steps:
      1. Encode + scale organisational fields using fitted builder.
      2. Embed each raw aspect text and reduce with per-aspect PCA.
      3. Map label keys to target_* columns, backfilling from repayment_rate.
      4. Persist rate_of_refund.
    """
    service = _get_bert_service()
    org_builder = _get_org_builder()
    pca_models = _get_pca_models()
    target_config = TargetConfig()
    features = record.features
    row: dict = {}

    # Organizational fields: apply fitted label encoders + scaler
    org_df = pd.DataFrame([{field: getattr(features, field) for field in ORG_FIELDS}])
    transformed_org_df = org_builder.transform(org_df)
    for field in ORG_FIELDS:
        row[field] = float(transformed_org_df[field].iloc[0])

    # BERT embeddings + per-aspect PCA reduction (384 -> configured components)
    for aspect, emb_col in zip(ASPECTS, ASPECT_EMB_COLS):
        text_key = f"{aspect}_aspect"
        text: str = getattr(features, text_key, "") or ""
        if text.strip():
            embedding: np.ndarray = service.generate_embeddings(text)
        else:
            embedding = np.zeros(service.embedding_dimension, dtype=np.float32)

        pca = pca_models[aspect]
        reduced: np.ndarray = np.asarray(
            pca.transform(np.asarray(embedding).reshape(1, -1))[0],
            dtype=np.float32,
        )
        row[emb_col] = reduced.tolist()

    # Target label columns
    for label_key, target_col in LABEL_TO_TARGET.items():
        label_value = getattr(record.labels, label_key)
        if label_value is None:
            repayment_rate = record.labels.repayment_rate
            if repayment_rate is None:
                raise ValueError(
                    "repayment_rate is required when any per-aspect label is missing"
                )
            label_value = target_config.classify_rate_of_refund(repayment_rate)
        row[target_col] = label_value

    # Preserve raw refund-rate target for downstream training pipelines.
    row["rate_of_refund"] = record.labels.repayment_rate

    return row


# ---------------------------------------------------------------------------
# CSV append
# ---------------------------------------------------------------------------


def append_to_csv(records: List[TrainRecord], csv_path: Path = TRAIN_CSV_PATH) -> int:
    """
    Engineer all records and append flattened rows to train.csv.

    Workflow:
      1. Decompress from zip if needed (unzip_csv).
      2. Create or append rows to CSV.

        Note:
            CSV compression is intentionally deferred until training completes.

    Creates the file with headers if it does not yet exist.
    Returns the number of rows appended.
    """
    # Step 1: Decompress if zipped
    unzip_csv(csv_path)

    # Step 2: Engineer and append
    rows = [_embed_and_engineer_record(r) for r in records]
    new_df = pd.DataFrame(rows)

    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined.to_csv(csv_path, index=False)
        logger.info(
            "Appended %d row(s) to %s (total: %d)",
            len(rows),
            csv_path,
            len(combined),
        )
    else:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        new_df.to_csv(csv_path, index=False)
        logger.info("Created %s with %d row(s)", csv_path, len(rows))

    return len(rows)


def zip_train_csv(csv_path: Path = TRAIN_CSV_PATH) -> None:
    """Compress train CSV after training is finished."""
    zip_csv(csv_path)


# ---------------------------------------------------------------------------
# Async training trigger
# ---------------------------------------------------------------------------


async def trigger_training(
    project_root: Path = PROJECT_ROOT,
    csv_path: Path | None = TRAIN_CSV_PATH,
) -> tuple[int, ChampionChallengerResult | None, str | None]:
    """
    Run training main() in an executor so return values can be captured.

    Optionally compresses the CSV after subprocess completion.

    Returns:
        Tuple of (return_code, champion_challenger_result, error_message)
    """
    logger.info("Launching in-process training from %s", project_root)
    loop = asyncio.get_running_loop()

    try:
        result: ChampionChallengerResult = await loop.run_in_executor(None, train_main)
    except Exception as exc:
        logger.exception("Training run failed")
        if csv_path is not None:
            zip_train_csv(csv_path)
        return 1, None, str(exc)

    if csv_path is not None:
        zip_train_csv(csv_path)

    return 0, result, None
