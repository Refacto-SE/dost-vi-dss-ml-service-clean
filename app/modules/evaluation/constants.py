"""
Evaluation Constants
Centralised section IDs, names, model key mappings, and evaluation configuration.

All hardcoded evaluation parameters live here as a single source of truth.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from app.core.config import settings

logger = logging.getLogger(__name__)


# ── Section Registry ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SectionDef:
    """Immutable definition of a single evaluation section."""

    section_id: str
    section_name: str
    model_key: str  # key used by the final-decision meta-model
    weight: float = 1.0  # default scoring weight


# Canonical list — order matters for the decision-model meta-feature vector.
SECTION_DEFS: Tuple[SectionDef, ...] = (
    SectionDef(
        section_id="550e8400-e29b-41d4-a716-446655440001",
        section_name="Technical Readiness",
        model_key="technological",
        weight=1.0,
    ),
    SectionDef(
        section_id="550e8400-e29b-41d4-a716-446655440002",
        section_name="Financial Capacity",
        model_key="financial",
        weight=1.2,
    ),
    SectionDef(
        section_id="550e8400-e29b-41d4-a716-446655440003",
        section_name="Organizational Readiness",
        model_key="organizational",
        weight=1.0,
    ),
    SectionDef(
        section_id="550e8400-e29b-41d4-a716-446655440004",
        section_name="Management Capability",
        model_key="management",
        weight=1.1,
    ),
    SectionDef(
        section_id="550e8400-e29b-41d4-a716-446655440005",
        section_name="Socio-Economic Impact",
        model_key="socio_economic",
        weight=1.0,
    ),
    SectionDef(
        section_id="550e8400-e29b-41d4-a716-446655440006",
        section_name="Environmental and Health Impact & Gender Sensitivity",
        model_key="environmental",
        weight=0.9,
    ),
)

# Convenience look-ups derived from the canonical list
SECTION_ID_TO_DEF: Dict[str, SectionDef] = {s.section_id: s for s in SECTION_DEFS}
MODEL_KEY_TO_DEF: Dict[str, SectionDef] = {s.model_key: s for s in SECTION_DEFS}
SECTION_ID_TO_MODEL_KEY: Dict[str, str] = {
    s.section_id: s.model_key for s in SECTION_DEFS
}
DEFAULT_SECTION_WEIGHTS: Dict[str, float] = {
    s.section_id: s.weight for s in SECTION_DEFS
}

# Short-hand IDs so callers can write ``SectionIds.TECHNICAL``
# instead of the raw UUID strings.


class SectionIds:
    """Short-hand constants for section UUIDs."""

    TECHNICAL = "550e8400-e29b-41d4-a716-446655440001"
    FINANCIAL = "550e8400-e29b-41d4-a716-446655440002"
    ORGANIZATIONAL = "550e8400-e29b-41d4-a716-446655440003"
    MANAGEMENT = "550e8400-e29b-41d4-a716-446655440004"
    SOCIO_ECONOMIC = "550e8400-e29b-41d4-a716-446655440005"
    ENVIRONMENTAL = "550e8400-e29b-41d4-a716-446655440006"
    MARKETING = "550e8400-e29b-41d4-a716-446655440007"  # reserved — not scored yet


# ── Score Thresholds ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ScoreThresholds:
    """Centralised thresholds used for status labels, summaries, and proba mapping."""

    # Status-label boundaries (from meta_processor.determine_status_label)
    # Maps to frontend: Likely Successful / Moderate Risk / At Risk / Needs Revision
    likely_successful: float = 75.0
    moderate_risk: float = 60.0
    at_risk: float = 45.0
    needs_revision: float = 0.0  # fallback — any score below at_risk

    # Summary / market-assessment boundaries
    exceptional_quality: float = 80.0
    strong_potential: float = 70.0
    solid_foundation: float = 60.0

    # Section-level classifiers
    high_performer: float = 75.0
    low_performer: float = 65.0
    low_scoring_section: float = 60.0

    # Score-to-proba mapping (final_decision_service)
    proba_high: float = 75.0
    proba_mid: float = 50.0

    # LLM skip threshold
    llm_skip: str = "None"  # temp: for demo


SCORE_THRESHOLDS = ScoreThresholds()


# ── Score-to-Probability Mapping ─────────────────────────────────────────────


@dataclass(frozen=True)
class ProbaMapping:
    """Probability vectors returned by ``_score_to_proba``."""

    high: Tuple[float, ...] = (0.05, 0.15, 0.80)
    mid: Tuple[float, ...] = (0.10, 0.70, 0.20)
    low: Tuple[float, ...] = (0.75, 0.20, 0.05)


PROBA_MAPPING = ProbaMapping()


# ── Financial Validation Rules ───────────────────────────────────────────────


@dataclass(frozen=True)
class FinancialRules:
    """Thresholds for financial validation in action-item generators."""

    ifund_ratio_min: float = 30.0
    ifund_ratio_max: float = 70.0
    min_equity_pct: float = 20.0
    min_financial_text_length: int = 500


FINANCIAL_RULES = FinancialRules()


# ── Text Length Thresholds ───────────────────────────────────────────────────


@dataclass(frozen=True)
class TextLengthThresholds:
    """Character-count thresholds used in action-item generators & env predictor."""

    missing: int = 50
    insufficient: int = 100
    min_aspect_text: int = 500  # used by financial & technical generators


TEXT_LENGTH_THRESHOLDS = TextLengthThresholds()


# ── Model Metadata Loader ───────────────────────────────────────────────────


@dataclass
class ModelMetadata:
    """Metadata loaded from a trained model's config.json / metrics.json."""

    model_name: str
    version_tag: str
    storage_path: str
    classifier: str = "unknown"
    num_classes: int = 3
    feature_dimension: int = 0


# Cache so each model dir is read at most once.
_metadata_cache: Dict[str, ModelMetadata] = {}


def load_model_metadata(
    model_dir: Path, fallback_name: str = "unknown"
) -> ModelMetadata:
    """
    Read ``config.json`` and ``metrics.json`` from *model_dir* and return
    a populated :class:`ModelMetadata`.

    Results are cached by the string representation of *model_dir*.

    Args:
        model_dir:     Directory containing ``config.json`` and optionally ``metrics.json``.
        fallback_name: Name used when config files are absent.

    Returns:
        ModelMetadata instance.
    """
    cache_key = str(model_dir)
    if cache_key in _metadata_cache:
        return _metadata_cache[cache_key]

    config: Dict[str, Any] = {}
    metrics: Dict[str, Any] = {}
    feature_schema: Dict[str, Any] = {}

    config_path = model_dir / "config.json"
    metrics_path = model_dir / "metrics.json"
    schema_path = model_dir / "feature_schema.json"

    if config_path.exists():
        try:
            with open(config_path) as f:
                config = json.load(f)
        except Exception as exc:
            logger.warning("Failed to read %s: %s", config_path, exc)

    if metrics_path.exists():
        try:
            with open(metrics_path) as f:
                metrics = json.load(f)
        except Exception as exc:
            logger.warning("Failed to read %s: %s", metrics_path, exc)

    if schema_path.exists():
        try:
            with open(schema_path) as f:
                feature_schema = json.load(f)
        except Exception as exc:
            logger.warning("Failed to read %s: %s", schema_path, exc)

    classifier = config.get("classifier") or metrics.get("best_model") or "unknown"
    best_f1 = metrics.get("best_f1_weighted")
    version_tag = f"v1-f1_{best_f1:.3f}" if best_f1 is not None else "v1.0.0"
    feature_dim = (
        feature_schema.get("feature_dimension")
        or feature_schema.get("total_dimension")
        or metrics.get("feature_dimension")
        or 0
    )
    num_classes = feature_schema.get("num_classes_per_model", 3)

    meta = ModelMetadata(
        model_name=classifier.lower().replace(" ", "-"),
        version_tag=version_tag,
        storage_path=str((model_dir / "model.pkl").relative_to(settings.project_root)),
        classifier=classifier,
        num_classes=num_classes,
        feature_dimension=feature_dim,
    )

    _metadata_cache[cache_key] = meta
    logger.debug("Loaded model metadata for %s: %s", model_dir, meta)
    return meta


# Pre-built helpers that resolve paths relative to trained_models_dir.


def get_aspect_model_metadata(aspect: str) -> ModelMetadata:
    """Load metadata for an aspect model (e.g. ``'financial'``)."""
    return load_model_metadata(
        settings.trained_models_dir / "aspect_models" / aspect,
        fallback_name=f"{aspect}-aspect-classifier",
    )


def get_organizational_model_metadata() -> ModelMetadata:
    """Load metadata for the organizational model."""
    return load_model_metadata(
        settings.trained_models_dir / "organizational_model",
        fallback_name="organizational-classifier",
    )


def get_final_decision_model_metadata() -> ModelMetadata:
    """Load metadata for the final decision model."""
    return load_model_metadata(
        settings.trained_models_dir / "final_decision_model",
        fallback_name="final-decision-classifier",
    )


# ── BERT Aspect Fields ──────────────────────────────────────────────────────

# Maps each aspect text field name to its corresponding BERT embedding key.
# Order is preserved for consistent feature vector construction.
ASPECT_FIELDS: Tuple[Tuple[str, str], ...] = tuple(
    (f"{aspect}_aspect", f"{aspect}_bert_embeddings")
    for aspect in settings.EXPECTED_ASPECTS
)


# ── BERT Embedding Dimension ────────────────────────────────────────────────

_bert_embedding_dim: Optional[int] = None


def get_bert_embedding_dim() -> int:
    """
    Return the BERT embedding dimension, derived from the loaded
    BERTEmbeddingService on first call and cached thereafter.

    Falls back to the ``feature_dimension`` recorded in the first
    aspect model's ``metrics.json`` if the BERT service has not been
    initialised yet.
    """
    global _bert_embedding_dim
    if _bert_embedding_dim is not None:
        return _bert_embedding_dim

    # Try the live BERT service first (already cached at module level
    # in bert_feature_extractor.py after the first request).
    try:
        from app.modules.evaluation.services.processors.bert_feature_extractor import (
            _bert_service,
        )

        if _bert_service is not None:
            _bert_embedding_dim = _bert_service.embedding_dimension
            return _bert_embedding_dim
    except Exception:
        pass

    # Fall back to metrics.json of the first BERT-backed aspect model.
    meta = get_aspect_model_metadata("financial")
    if meta.feature_dimension > 0:
        _bert_embedding_dim = meta.feature_dimension
        return _bert_embedding_dim

    # Absolute last resort — matches ``sentence-transformers/all-MiniLM-L6-v2``
    _bert_embedding_dim = 384
    return _bert_embedding_dim


def set_bert_embedding_dim(dim: int) -> None:
    """Explicitly set the cached BERT embedding dimension (called by the BERT service)."""
    global _bert_embedding_dim
    _bert_embedding_dim = dim


__all__ = [
    # Section registry
    "SectionDef",
    "SECTION_DEFS",
    "SECTION_ID_TO_DEF",
    "MODEL_KEY_TO_DEF",
    "SECTION_ID_TO_MODEL_KEY",
    "DEFAULT_SECTION_WEIGHTS",
    "SectionIds",
    # Thresholds & rules
    "ScoreThresholds",
    "SCORE_THRESHOLDS",
    "ProbaMapping",
    "PROBA_MAPPING",
    "FinancialRules",
    "FINANCIAL_RULES",
    "TextLengthThresholds",
    "TEXT_LENGTH_THRESHOLDS",
    # Model metadata
    "ModelMetadata",
    "load_model_metadata",
    "get_aspect_model_metadata",
    "get_organizational_model_metadata",
    "get_final_decision_model_metadata",
    # BERT dim
    "get_bert_embedding_dim",
    "set_bert_embedding_dim",
    # BERT aspect fields
    "ASPECT_FIELDS",
]
