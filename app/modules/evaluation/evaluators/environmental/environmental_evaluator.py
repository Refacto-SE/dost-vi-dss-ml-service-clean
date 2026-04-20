"""
Environmental Evaluator
Orchestrates prediction, SHAP explanation, and action item generation
for the Environmental and Health Impact & Gender Sensitivity section.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

from ..base_evaluator import BaseEvaluator
from . import (
    EnvironmentalPredictor,
    EnvironmentalShapExplainer,
    EnvironmentalActionItemGenerator,
)
from app.modules.evaluation.constants import (
    SectionIds,
    get_aspect_model_metadata,
)
from app.modules.evaluation.dto import ModelMetadataDto, SectionEvaluationDto
from app.ml.training.config.target_config import TargetConfig

logger = logging.getLogger(__name__)


class EnvironmentalEvaluator(BaseEvaluator):
    """Evaluate environmental and health impact & gender sensitivity section"""

    def __init__(self):
        super().__init__(
            SectionIds.ENVIRONMENTAL,
            "Environmental and Health Impact & Gender Sensitivity",
        )
        self._predictor = EnvironmentalPredictor()
        self._explainer = EnvironmentalShapExplainer()
        self._generator = EnvironmentalActionItemGenerator()
        self._model_meta = get_aspect_model_metadata("environmental")

    async def evaluate(
        self,
        data: Dict[str, Any],
        tna_data: Optional[Dict[str, Any]] = None,
    ) -> SectionEvaluationDto:
        """
        Evaluate environmental and health impact & gender sensitivity aspects.

        Args:
            data: Extracted project data dictionary containing:
                - environmental_bert_embeddings: BERT embeddings for environmental aspect
                - optional per-aspect embedding vectors used by evaluators
            tna_data: Optional TNA aspect texts for additional LLM context.

        Returns:
            SectionEvaluationDto with evaluation results.
        """
        logger.info(
            "Evaluating Environmental and Health Impact & Gender Sensitivity section"
        )

        # Use environmental-specific BERT embeddings, fall back to a zero vector
        feature_dim = self._model_meta.feature_dimension or 50
        feature_vector: np.ndarray = self._get_embedding_or_fallback(
            data, "environmental_bert_embeddings", feature_dim
        )

        # 1. Predict
        success_score, confidence_score = self._predictor.predict(feature_vector)

        # 2. Classify score into label using TargetConfig thresholds
        success_label = TargetConfig().classify_rate_of_refund(success_score).title()

        # 3. Explain
        explanation = self._explainer.explain(
            feature_vector=feature_vector,
            success_score=success_score,
        )

        # 4. Generate action items / recommendations
        tna_text = (tna_data or {}).get("environmental_aspect", "")
        recommendations = await self._generator.generate(data, success_label, tna_text)

        logger.info(
            "Environmental evaluation completed: score=%.1f, label=%s, confidence=%.1f",
            success_score,
            success_label,
            confidence_score,
        )

        dto = SectionEvaluationDto(
            section_id=self.section_id,
            section_name=self.section_name,
            success_label=success_label,
            confidence_score=confidence_score,
            explanation=explanation,
            recommendations=recommendations,
            model_version=ModelMetadataDto(
                model_name=self._model_meta.model_name,
                version_tag=self._model_meta.version_tag,
                storage_path=self._model_meta.storage_path,
            ),
        )
        dto._success_score = success_score
        return dto
