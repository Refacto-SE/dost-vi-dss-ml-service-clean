"""
Retrain service.

Responsibilities:
  1. Embed raw aspect texts via the existing BERT singleton.
  2. Flatten each record into a CSV row (org features + embeddings + labels).
  3. Append flattened rows to train.csv.
  4. Trigger `poetry run train` as an asyncio subprocess.
  5. Compress train.csv to train.zip to save disk space.
"""

import asyncio
import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from app.core.config import settings
from app.modules.retrain.schemas import TrainRecord
from app.modules.retrain.utils import unzip_csv, zip_csv

logger = logging.getLogger(__name__)

__all__ = ["append_to_csv", "trigger_training"]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Aspect field name → CSV embedding column name
# Mirrors ASPECT_FIELDS in evaluation/constants.py
ASPECTS = settings.EXPECTED_ASPECTS  # e.g. ["marketing", "technological", ...]

ASPECT_TEXT_KEYS = [f"{a}_aspect" for a in ASPECTS]  # feature field names
ASPECT_EMB_COLS = [f"{a}_bert_embeddings" for a in ASPECTS]  # CSV column names

# Payload label key → CSV target column name
LABEL_TO_TARGET: dict[str, str] = {f"{a}_aspect": f"target_{a}" for a in ASPECTS}

# Paths
TRAIN_CSV_PATH: Path = settings.csv_dir / "train.csv"
PROJECT_ROOT: Path = settings.project_root


# ---------------------------------------------------------------------------
# BERT singleton (reuse the same instance as the /evaluate pipeline)
# ---------------------------------------------------------------------------


def _get_bert_service():
    """Return the shared BERTEmbeddingService singleton (lazy-loaded)."""
    from app.modules.evaluation.services.processors.bert_feature_extractor import (
        _get_bert_service as _eval_get_bert_service,
    )

    return _eval_get_bert_service()


# ---------------------------------------------------------------------------
# Record flattening
# ---------------------------------------------------------------------------


def _embed_record(record: TrainRecord) -> dict:
    """
    Convert a TrainRecord into a flat CSV row dict.

    Steps:
      1. Copy organisational features as-is.
      2. Embed each aspect's raw text → numpy array → serialised list string.
      3. Map label keys to target_* column names.
    """
    service = _get_bert_service()
    features = record.features
    row: dict = {}

    # Organisational features
    org_fields = [
        "profit_status",
        "organization_type",
        "enterprise_type",
        "years_operated",
        "total_workers",
        "ifund",
        "total_project_cost",
        "proponent_equity",
    ]
    for field in org_fields:
        row[field] = getattr(features, field)

    # BERT embeddings — one column per aspect
    for aspect, emb_col in zip(ASPECTS, ASPECT_EMB_COLS):
        text_key = f"{aspect}_aspect"
        text: str = getattr(features, text_key, "") or ""
        if text.strip():
            embedding: np.ndarray = service.generate_embeddings(text)
        else:
            embedding = np.zeros(service.embedding_dimension, dtype=np.float32)
        # Store as a string representation of a list (matches DataLoader._parse_embedding)
        row[emb_col] = embedding.tolist()

    # Target label columns
    for label_key, target_col in LABEL_TO_TARGET.items():
        row[target_col] = getattr(record.labels, label_key)

    return row


# ---------------------------------------------------------------------------
# CSV append
# ---------------------------------------------------------------------------


def append_to_csv(records: List[TrainRecord], csv_path: Path = TRAIN_CSV_PATH) -> int:
    """
    Embed all records and append flattened rows to train.csv.

    Workflow:
      1. Decompress from zip if needed (unzip_csv).
      2. Create or append rows to CSV.
      3. Compress back to zip (zip_csv).

    Creates the file with headers if it does not yet exist.
    Returns the number of rows appended.
    """
    # Step 1: Decompress if zipped
    unzip_csv(csv_path)

    # Step 2: Embed and append
    rows = [_embed_record(r) for r in records]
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

    # Step 3: Compress back to zip
    zip_csv(csv_path)

    return len(rows)


# ---------------------------------------------------------------------------
# Async training trigger
# ---------------------------------------------------------------------------


async def trigger_training(
    project_root: Path = PROJECT_ROOT,
) -> asyncio.subprocess.Process:
    """
    Launch `poetry run train` as an asyncio subprocess from the project root.

    Returns the Process object; the caller decides whether to await completion.
    """
    logger.info("Launching training subprocess in %s", project_root)
    process = await asyncio.create_subprocess_exec(
        "poetry",
        "run",
        "train",
        cwd=str(project_root),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    return process
