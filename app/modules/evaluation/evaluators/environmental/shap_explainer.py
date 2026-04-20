"""
Environmental SHAP Explainer
Generates SHAP-based explanations for the environmental aspect prediction.
"""

import logging
from pathlib import Path
from typing import Any, Optional

from app.core.config import settings
from app.modules.evaluation.evaluators.base_shap_explainer import BaseShapExplainer
from app.modules.evaluation.utils.shap_factory import get_explainer_for_model

logger = logging.getLogger(__name__)

_MODEL_PATH: Path = (
    settings.trained_models_dir / "aspect_models" / "environmental" / "model.pkl"
)


class EnvironmentalShapExplainer(BaseShapExplainer):
    """Produces human-readable explanations from SHAP values for the environmental model."""

    def _load_shap_explainer(self) -> Any:
        return get_explainer_for_model(_MODEL_PATH)

    def _shap_aspect_label(self) -> str:
        return "environmental aspect quality"

    def _derive_key_insights(
        self, score: float, key_points: Optional[list[str]]
    ) -> str:
        if key_points:
            return "; ".join(key_points)
        if score >= 80:
            return (
                "Comprehensive environmental, health, and gender sensitivity measures"
            )
        if score >= 60:
            return "Adequate environmental and social considerations with room for improvement"
        return (
            "Environmental, health, and gender sensitivity aspects require development"
        )

    def _fallback_reasoning(self, score: float) -> str:
        if score >= 80:
            return (
                "Excellent environmental, health, and gender sensitivity considerations. "
                "The project demonstrates strong commitment to sustainability and inclusivity."
            )
        if score >= 60:
            return (
                "Good environmental and social considerations with room for improvement. "
                "Additional focus on comprehensive impact assessment and mitigation strategies "
                "would strengthen the proposal."
            )
        if score >= 40:
            return (
                "Adequate baseline environmental and social measures. "
                "Significant enhancements needed in environmental impact assessment, "
                "health protocols, and gender inclusivity."
            )
        return (
            "Environmental, health, and gender sensitivity aspects require substantial "
            "development. Comprehensive assessments and frameworks needed across all areas "
            "to ensure project sustainability and social responsibility."
        )

    def _top_feature_label(self, top_idx: int) -> str:
        return f"embedding feature {top_idx}"
