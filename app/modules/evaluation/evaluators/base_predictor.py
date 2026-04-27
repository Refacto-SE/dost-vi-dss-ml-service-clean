"""
Base Predictor
Shared model-loading and inference logic for all sklearn-backed aspect predictors.

Each aspect predictor only needs to supply:
  - model_path   : Path to the serialised .pkl file
  - aspect_label : Short label used in debug log messages (e.g. "Financial")

The EnvironmentalPredictor is intentionally excluded — it has no backing
model and a different predict() signature (takes a raw data dict, not a
feature vector).
"""

import logging
import pickle
from pathlib import Path
from typing import Any, Tuple

import numpy as np

from app.utils.model_input_adapter import adapt_features_for_model

logger = logging.getLogger(__name__)

# Per-path model cache so multiple instances sharing the same path reuse one object.
_model_cache: dict[Path, Any] = {}


def load_model(model_path: Path, label: str) -> Any:
    """
    Load a pickled sklearn model from disk, caching it in memory by path.

    Args:
        model_path: Absolute path to the .pkl file.
        label:      Human-readable label used in the log message.

    Returns:
        The loaded sklearn estimator.
    """
    if model_path not in _model_cache:
        with open(model_path, "rb") as f:
            _model_cache[model_path] = pickle.load(f)
        logger.info(f"{label} model loaded from {model_path}")
    return _model_cache[model_path]


class BasePredictor:
    """
    Abstract-style base for all model-backed aspect predictors.

    Subclasses are created by simply passing the model path and label
    to __init__ — no method overrides required for the standard case.

    Usage::

        class FinancialPredictor(BasePredictor):
            def __init__(self):
                super().__init__(
                    model_path=settings.trained_models_dir / "aspect_models" / "financial" / "model.pkl",
                    aspect_label="Financial",
                )
    """

    def __init__(self, model_path: Path, aspect_label: str) -> None:
        """
        Args:
            model_path:   Absolute path to the serialised .pkl model file.
            aspect_label: Short label for log messages, e.g. "Financial".
        """
        self._model_path = model_path
        self._aspect_label = aspect_label

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def load_model(self) -> Any:
        """
        Return the cached sklearn model for this predictor, loading it on
        first call.

        Exposed as a public method so external callers (e.g. section_processor)
        can retrieve the raw model without going through predict().
        """
        return load_model(self._model_path, self._aspect_label)

    def predict(self, feature_vector: np.ndarray) -> Tuple[float, float]:
        """
        Run inference and return (success_score, confidence_score).

        Args:
            feature_vector: 1-D numpy array of model input features.

        Returns:
            Tuple of (success_score, confidence_score) both in [0, 100].
        """
        model = self.load_model()
        vec = feature_vector.reshape(1, -1)
        model_input = adapt_features_for_model(model, vec)

        proba: np.ndarray = model.predict_proba(model_input)[0]
        predicted_class: int = int(np.argmax(proba))
        confidence_score: float = float(proba[predicted_class]) * 100

        # Map class index → evenly-spaced success score bucket
        # e.g. 3 classes → 0→33, 1→67, 2→100  |  4 classes → 0→25 … 3→100
        n_classes = len(proba)
        success_score: float = ((predicted_class + 1) / n_classes) * 100

        logger.debug(
            f"{self._aspect_label} prediction — class={predicted_class}, success={success_score:.1f}, confidence={confidence_score:.1f}"
        )
        return success_score, confidence_score
