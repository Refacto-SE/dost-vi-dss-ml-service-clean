"""
Mock Base Evaluator
Base class for all section evaluators
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any

from app.modules.evaluation.dto import (
    CategoryName,
    SectionEvaluationDto,
    EvaluationExplanationDto,
    RecommendationDto,
    ModelMetadataDto,
)
from app.ml.training.config.target_config import TargetConfig

logger = logging.getLogger(__name__)


class BaseEvaluator(ABC):
    """Base class for all evaluators"""

    def __init__(self, section_id: str, section_name: CategoryName):
        """
        Initialize the evaluator

        Args:
            section_id: Unique identifier for the section
            section_name: Human-readable name for the section
        """
        self.section_id = section_id
        self.section_name: CategoryName = section_name

    def _get_embedding_or_fallback(
        self, data: Dict[str, Any], embedding_key: str, feature_dim: int
    ) -> Any:
        """
        Retrieve an embedding from data, logging if fallback to zeros is used.

        Args:
            data: Dictionary containing extracted data and embeddings.
            embedding_key: Key to look up (e.g., "technological_bert_embeddings").
            feature_dim: Dimension of the embedding; used for zero-vector fallback.

        Returns:
            Numpy array of shape (feature_dim,), either the embedding or zeros.
        """
        import numpy as np

        if embedding_key not in data:
            logger.warning(
                f"{embedding_key} not found; using zero-vector fallback (dim={feature_dim})"
            )
            return np.zeros(feature_dim, dtype=np.float32)
        return data[embedding_key]

    def _get_embedding_or_fallback(
        self, data: Dict[str, Any], embedding_key: str, feature_dim: int
    ) -> Any:
        """
        Retrieve an embedding from data, logging if fallback to zeros is used.

        Args:
            data: Dictionary containing extracted data and embeddings.
            embedding_key: Key to look up (e.g., "technological_bert_embeddings").
            feature_dim: Dimension of the embedding; used for zero-vector fallback.

        Returns:
            Numpy array of shape (feature_dim,), either the embedding or zeros.
        """
        import numpy as np

        if embedding_key not in data:
            logger.warning(
                f"{embedding_key} not found; using zero-vector fallback (dim={feature_dim})"
            )
            return np.zeros(feature_dim, dtype=np.float32)
        return data[embedding_key]

    @abstractmethod
    async def evaluate(
        self,
        data: Dict[str, Any],
        tna_data: Optional[Dict[str, Any]] = None,
    ) -> SectionEvaluationDto:
        """
        Evaluate a section and return results

        Args:
            data: Dictionary containing all extracted data
            tna_data: Optional dictionary with TNA aspect texts for this section

        Returns:
            SectionEvaluationDto object with scores and recommendations
        """
        pass

    def _create_evaluation(
        self,
        score: float,
        confidence_score: float,
        reasoning: str,
        key_insights: str,
        recommendations: List[RecommendationDto],
    ) -> SectionEvaluationDto:
        """
        Helper method to create SectionEvaluationDto object

        Args:
            score: Numeric score (0-100)
            confidence_score: Confidence score (0-100)
            reasoning: Detailed reasoning
            key_insights: Key insights from evaluation
            recommendations: List of recommendations

        Returns:
            SectionEvaluationDto object
        """

        success_label = TargetConfig().classify_rate_of_refund(score).title()

        dto = SectionEvaluationDto(
            section_id=self.section_id,
            section_name=self.section_name,
            success_label=success_label,
            confidence_score=confidence_score,
            explanation=EvaluationExplanationDto(
                reasoning=reasoning,
                key_insights=key_insights,
            ),
            recommendations=recommendations,
            model_version=ModelMetadataDto(
                model_name="rule-based-evaluator",
                version_tag="v1.0.0",
                storage_path="N/A",  # rule-based; no trained model file
            ),
        )
        dto._success_score = score
        return dto
