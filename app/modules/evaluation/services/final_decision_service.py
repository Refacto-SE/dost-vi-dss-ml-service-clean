"""
Decision Service
Computes an overall project score using a weighted average of section scores.
"""

import logging
from typing import List, Tuple

import numpy as np

from app.modules.evaluation.constants import (
    DEFAULT_SECTION_WEIGHTS,
)
from app.modules.evaluation.dto import SectionEvaluationDto
from app.modules.evaluation.constants import SectionIds, SCORE_THRESHOLDS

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
        org_probas: np.ndarray | None = None,
    ) -> Tuple[float, float]:
        """
        Produce (overall_success_rate, overall_confidence) via weighted average.

        Args:
            sections: List of section evaluation results (each carrying a
                      private ``_success_score`` and a public
                      ``confidence_score``).
            org_probas: Optional 1-D probability array from the organizational
                        predictor. If provided, its success probability and
                        confidence are folded into the weighted average.

        Returns:
            Tuple of (overall_success_rate, overall_confidence), both
            rounded to 2 decimal places and expressed in [0, 100].
        """
        if not sections and org_probas is None:
            logger.warning(
                "DecisionService.calculate called with no sections and no org_probas; returning 0, 0"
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

        if org_probas is not None and len(org_probas) > 0:
            org_weight = DEFAULT_SECTION_WEIGHTS.get(SectionIds.ORGANIZATIONAL, 1.0)

            predicted_class = int(np.argmax(org_probas))
            n_classes = len(org_probas)
            org_score = ((predicted_class + 1) / n_classes) * 100.0
            org_confidence = float(org_probas[predicted_class]) * 100.0

            weighted_score += org_score * org_weight
            weighted_confidence += org_confidence * org_weight
            total_weight += org_weight

        if total_weight == 0.0:
            return 0.0, 0.0

        overall_success_rate = min(
            weighted_score / total_weight,
            SCORE_THRESHOLDS.final_score_cap,
        )
        overall_confidence = weighted_confidence / total_weight

        logger.info(
            "Weighted average — success=%.1f, confidence=%.1f (total_weight=%.2f)",
            overall_success_rate,
            overall_confidence,
            total_weight,
        )

        return round(overall_success_rate, 2), round(overall_confidence, 2)
