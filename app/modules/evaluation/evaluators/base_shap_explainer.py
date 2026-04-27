"""
Base SHAP Explainer
Shared SHAP computation logic for all model-backed aspect explainers.

Subclasses must implement:
  - _load_shap_explainer()  → returns a ready-to-use SHAP explainer or None
  - _shap_aspect_label      → short label used in the SHAP reasoning sentence
                              e.g. "financial aspect quality"
  - _derive_key_insights()  → aspect-specific key insight string
  - _fallback_reasoning()   → score-based reasoning when SHAP is unavailable
  - _top_feature_label()    → human-readable name for the top feature index
                              (default: "embedding feature #<idx>")

The EnvironmentalShapExplainer is intentionally excluded — it has no backing
model and a different ``explain()`` signature (no ``feature_vector`` arg).
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Optional, cast

import numpy as np

from app.modules.evaluation.dto import EvaluationExplanationDto

logger = logging.getLogger(__name__)


class BaseShapExplainer(ABC):
    """
    Abstract base for all model-backed SHAP explainers.

    Handles the full explain() orchestration and the SHAP value
    normalisation that is identical across every aspect explainer.
    Subclasses only need to supply aspect-specific text and the
    concrete SHAP explainer instance.
    """

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def explain(
        self,
        feature_vector: np.ndarray,
        success_score: float,
        fallback_key_points: Optional[list[str]] = None,
    ) -> EvaluationExplanationDto:
        """
        Build an EvaluationExplanationDto using SHAP values when available,
        falling back to score-based text otherwise.

        Args:
            feature_vector: 1-D numpy array of model input features.
            success_score: Predicted success score (0–100).
            fallback_key_points: Optional list of rule-derived key points.

        Returns:
            EvaluationExplanationDto with reasoning and key_insights.
        """
        key_insights = self._derive_key_insights(success_score, fallback_key_points)
        reasoning = self._derive_reasoning(success_score, feature_vector)

        return EvaluationExplanationDto(
            reasoning=reasoning,
            key_insights=key_insights,
        )

    # ------------------------------------------------------------------ #
    # Abstract interface — subclasses must implement these                 #
    # ------------------------------------------------------------------ #

    @abstractmethod
    def _load_shap_explainer(self) -> Any:
        """Return a cached, ready-to-use SHAP explainer, or None on failure."""

    @abstractmethod
    def _derive_key_insights(
        self, score: float, key_points: Optional[list[str]]
    ) -> str:
        """Return the aspect-specific key insight string."""

    @abstractmethod
    def _fallback_reasoning(self, score: float) -> str:
        """Return a score-based reasoning string used when SHAP is unavailable."""

    # ------------------------------------------------------------------ #
    # Overridable helpers                                                  #
    # ------------------------------------------------------------------ #

    def _shap_aspect_label(self) -> str:
        """
        Short phrase describing what the score measures, used in the
        SHAP-driven reasoning sentence.

        e.g. "financial aspect quality", "management capability"

        Override in subclasses for a more specific label.
        """
        return "aspect quality"

    def _top_feature_label(self, top_idx: int) -> str:
        """
        Human-readable label for the most important feature.

        The base implementation returns "embedding feature #<idx>".
        Subclasses that have named features (e.g. OrganizationalShapExplainer)
        should override this to return the feature name.

        Args:
            top_idx: Index of the most important feature in the importance array.

        Returns:
            Human-readable label string.
        """
        return f"embedding feature #{top_idx}"

    # ------------------------------------------------------------------ #
    # Private — shared SHAP computation                                    #
    # ------------------------------------------------------------------ #

    def _derive_reasoning(self, score: float, feature_vector: np.ndarray) -> str:
        """
        Compute SHAP-based reasoning if the explainer is available,
        otherwise delegate to _fallback_reasoning().

        The normalisation block handles both SHAP output formats:
          - SHAP <0.46  → list of (n_samples, n_features) arrays, one per class
          - SHAP ≥0.46  → single ndarray of shape (n_samples, n_features, n_classes)
        """
        explainer = self._load_shap_explainer()
        if explainer is not None:
            try:
                shap_values = explainer.shap_values(feature_vector.reshape(1, -1))

                # Normalise to a 1-D importance array (n_features,)
                if isinstance(shap_values, list):
                    # Older SHAP: list of (n_samples, n_features) — one per class
                    sv_list = cast(list[np.ndarray], shap_values)
                    importance = np.sum([np.abs(sv[0]) for sv in sv_list], axis=0)
                else:
                    # Newer SHAP: (n_samples, n_features) or (n_samples, n_features, n_classes)
                    arr = shap_values[0]  # drop sample dim
                    importance = (
                        np.abs(arr).sum(axis=-1) if arr.ndim > 1 else np.abs(arr)
                    )

                top_idx = int(np.argsort(importance)[-1])
                feature_label = self._top_feature_label(top_idx)
                return (
                    f"Model confidence driven by {feature_label}. "
                    f"Score of {score:.1f} reflects the {self._shap_aspect_label()} "
                    f"relative to the trained distribution."
                )
            except Exception as e:
                logger.warning(f"SHAP explanation failed, using fallback: {e}")

        return self._fallback_reasoning(score)
