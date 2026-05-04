import logging
import numpy as np
import pickle
import warnings
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Suppress SHAP internal debug logs
logging.getLogger("shap").setLevel(logging.ERROR)
logging.getLogger("shap.explainers").setLevel(logging.ERROR)

# Suppress runtime warnings from SHAP
warnings.filterwarnings("ignore", category=RuntimeWarning, module=".*shap.*")

_explainer_cache: dict[Path, Any] = {}


def _resolve_background_shape(
    model: Any, background_shape: tuple[int, int]
) -> tuple[int, int]:
    """Resolve a model-compatible SHAP background shape.

    Prefers the estimator's learned feature dimension (``n_features_in_``)
    whenever available, and falls back to the provided default shape.

    Args:
        model: Trained estimator used for inference.
        background_shape: Fallback shape provided by the caller.

    Returns:
        A 2D shape tuple ``(n_rows, n_features)`` compatible with ``model``.
    """
    n_rows = max(1, int(background_shape[0]))
    model_feature_dim = getattr(model, "n_features_in_", None)

    if isinstance(model_feature_dim, (int, np.integer)) and int(model_feature_dim) > 0:
        resolved_shape = (n_rows, int(model_feature_dim))
        if resolved_shape != background_shape:
            logger.info(
                f"Adjusting SHAP background shape from {background_shape} to {resolved_shape} for {type(model).__name__}"
            )
        return resolved_shape

    return background_shape


def create_shap_explainer(model, background_shape=(1, 384)):
    """
    Automates the SHAP explainer initialization by trying TreeExplainer,
    then falling back to KernelExplainer if the model type is not supported.
    """
    import shap

    model_name = type(model).__name__

    try:
        explainer = shap.TreeExplainer(model)
        logger.info(f"SHAP explainer for {model_name} initialised (TreeExplainer)")
        return explainer
    except Exception as e:
        logger.info(
            f"TreeExplainer failed for {model_name}: {e}. Falling back to KernelExplainer."
        )

        try:
            resolved_background_shape = _resolve_background_shape(
                model, background_shape
            )

            background = np.zeros(resolved_background_shape, dtype=np.float64)
            predict_fn = getattr(model, "predict_proba", model.predict)
            explainer = shap.KernelExplainer(predict_fn, background)
            logger.info(
                f"SHAP explainer for {model_name} initialised (KernelExplainer)"
            )
            return explainer
        except Exception as e2:
            logger.error(
                f"Failed to initialise any SHAP explainer for {model_name}: {e2}"
            )
            raise


def get_explainer_for_model(model_path: Path, background_shape=(1, 384)):
    """Loads a model from a path and returns a cached SHAP explainer."""
    if model_path not in _explainer_cache:
        try:
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            _explainer_cache[model_path] = create_shap_explainer(
                model, background_shape=background_shape
            )
        except Exception as e:
            logger.warning(
                f"Could not initialise SHAP explainer from {model_path}: {e}"
            )
            _explainer_cache[model_path] = None
    return _explainer_cache[model_path]
