"""Inference-time PCA model loading utilities."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Module-level cache keyed by model path string.
_PCA_MODEL_CACHE: dict[str, Any] = {}


def load_pca_model(path: Path | str) -> object | None:
    """Load and cache a fitted PCA model from disk.

    Args:
        path: Path to a serialized PCA model (``.pkl``).

    Returns:
        Loaded PCA model instance, or ``None`` when loading fails.
    """
    pca_path = Path(path)
    cache_key = str(pca_path)

    if cache_key in _PCA_MODEL_CACHE:
        return _PCA_MODEL_CACHE[cache_key]

    try:
        with open(pca_path, "rb") as model_file:
            model = pickle.load(model_file)
    except Exception as exc:
        logger.warning(f"Failed to load PCA model at {pca_path}: {exc}")
        return None

    _PCA_MODEL_CACHE[cache_key] = model
    return model
