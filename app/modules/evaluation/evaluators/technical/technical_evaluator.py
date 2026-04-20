"""
Technical Evaluator
Orchestrates prediction, SHAP explanation, and action item generation
for the Technical Readiness section.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

from ..base_evaluator import BaseEvaluator
from . import (
    TechnicalPredictor,
    TechnicalShapExplainer,
    TechnicalActionItemGenerator,
)
from app.modules.evaluation.constants import (
    SectionIds,
    get_aspect_model_metadata,
)
from app.modules.evaluation.dto import ModelMetadataDto, SectionEvaluationDto
from app.ml.training.config.target_config import TargetConfig

logger = logging.getLogger(__name__)


class TechnicalEvaluator(BaseEvaluator):
    """Evaluate technical approach section"""

    def __init__(self):
        super().__init__(SectionIds.TECHNICAL, "Technical Readiness")
        self._predictor = TechnicalPredictor()
        self._explainer = TechnicalShapExplainer()
        self._generator = TechnicalActionItemGenerator()
        self._model_meta = get_aspect_model_metadata("technological")

    async def evaluate(
        self,
        data: Dict[str, Any],
        tna_data: Optional[Dict[str, Any]] = None,
    ) -> SectionEvaluationDto:
        """
        Evaluate technical approach and feasibility.

        Args:
            data: Extracted project data dictionary containing technical fields
            and optional ``technological_bert_embeddings`` vector.
            tna_data: Optional TNA aspect texts for additional LLM context.

        Returns:
            SectionEvaluationDto with technical analysis results.
        """
        logger.info("Evaluating Technical Readiness section")

        # Use technological-specific BERT embeddings, fall back to a zero vector
        feature_dim = self._model_meta.feature_dimension or 50
        feature_vector: np.ndarray = self._get_embedding_or_fallback(
            data, "technological_bert_embeddings", feature_dim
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
        tna_text = (tna_data or {}).get("technological_aspect", "")
        recommendations = await self._generator.generate(data, success_label, tna_text)

        logger.info(
            "Technical evaluation completed: score=%.1f, label=%s, confidence=%.1f",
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
