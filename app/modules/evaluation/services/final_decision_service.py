"""
Decision Service
Computes an overall project score using a weighted average of section scores.
"""

import logging
from typing import List, Tuple

from app.modules.evaluation.constants import (
    DEFAULT_SECTION_WEIGHTS,
)
from app.modules.evaluation.dto import SectionEvaluationDto

logger = logging.getLogger(__name__)


class DecisionService:
    """
    Produces an overall project verdict by taking a weighted average
    of the individual section success scores.

    Weights are sourced from SECTION_DEFS in constants.py.
    """

    def calculate(
        self,
        sections: List[SectionEvaluationDto],
    ) -> Tuple[float, float]:
        """
        Produce (overall_success_rate, overall_confidence) via weighted average.

        Args:
            sections: List of section evaluation results (each carrying a
                      private ``_success_score`` and a public
                      ``confidence_score``).

        Returns:
            Tuple of (overall_success_rate, overall_confidence), both
            rounded to 2 decimal places and expressed in [0, 100].
        """
        if not sections:
            logger.warning(
                "DecisionService.calculate called with no sections; returning 0, 0"
            )
            return 0.0, 0.0

        total_weight = 0.0
        weighted_score = 0.0
        weighted_confidence = 0.0

        for section in sections:
            weight = DEFAULT_SECTION_WEIGHTS.get(section.section_id, 1.0)
            weighted_score += section._success_score * weight
            weighted_confidence += section.confidence_score * weight
            total_weight += weight

        if total_weight == 0.0:
            return 0.0, 0.0

        overall_success_rate = weighted_score / total_weight
        overall_confidence = weighted_confidence / total_weight

        logger.info(
            "Weighted average — success=%.1f, confidence=%.1f (total_weight=%.2f)",
            overall_success_rate,
            overall_confidence,
            total_weight,
        )

        return round(overall_success_rate, 2), round(overall_confidence, 2)
