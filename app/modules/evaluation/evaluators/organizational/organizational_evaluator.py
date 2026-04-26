"""
Organizational Evaluator
Orchestrates prediction, SHAP explanation, and action item generation
for the Organizational Readiness section.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

from ..base_evaluator import BaseEvaluator
from . import (
    OrganizationalPredictor,
    OrganizationalShapExplainer,
    OrganizationalActionItemGenerator,
)
from app.modules.evaluation.constants import (
    SectionIds,
    get_organizational_model_metadata,
)
from app.modules.evaluation.dto import ModelMetadataDto, SectionEvaluationDto
from app.ml.training.config.target_config import TargetConfig

logger = logging.getLogger(__name__)


class OrganizationalEvaluator(BaseEvaluator):
    """Evaluate organizational capacity section"""

    def __init__(self):
        super().__init__(SectionIds.ORGANIZATIONAL, "Organizational Readiness")
        self._predictor = OrganizationalPredictor()
        self._explainer = OrganizationalShapExplainer()
        self._generator = OrganizationalActionItemGenerator()
        self._model_meta = get_organizational_model_metadata()

    async def evaluate(
        self,
        data: Dict[str, Any],
        tna_data: Optional[Dict[str, Any]] = None,
    ) -> SectionEvaluationDto:
        """
        Evaluate organizational capacity of the proponent.

        Args:
            data: Extracted project data dictionary containing organizational fields
                  and an ``org_feature_vector`` key with a numpy array of structured
                  features (organization_type, enterprise_type, profit_status,
                  years_operated, total_workers).
            tna_data: Optional TNA aspect texts for additional LLM context.

        Returns:
            SectionEvaluationDto with organizational capacity results.
        """
        logger.info("Evaluating Organizational Readiness section")

        org_dim = self._model_meta.feature_dimension or 384
        feature_vector: np.ndarray = data.get(
            "org_feature_vector", np.zeros(org_dim, dtype=np.float32)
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
        # Organizational uses management_aspect as the closest TNA counterpart
        tna_text = (tna_data or {}).get("management_aspect", "")
        recommendations = await self._generator.generate(data, success_label, tna_text)

        logger.info(
            f"Organizational evaluation completed: score={success_score:.1f}, label={success_label}, confidence={confidence_score:.1f}"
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
