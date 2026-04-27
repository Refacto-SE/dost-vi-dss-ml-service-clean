"""
Recommendation Summary Generator
Generates an overall recommendation summary from all section evaluations.
Uses the local Ollama LLM when available, falls back to rule-based generation.
"""

import logging
from typing import List, Optional

from app.modules.evaluation.constants import SCORE_THRESHOLDS
from app.modules.evaluation.dto import RecommendationDto, SectionEvaluationDto

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a DOST (Department of Science and Technology) project evaluation analyst. "
    "Given the section-by-section recommendations of a project proposal evaluation, "
    "write a concise overall recommendation summary for the evaluating committee. "
    "Return ONLY a plain-text paragraph — no JSON, no bullet points, no headers. "
    "The summary must be exactly 3 sentences. "
    "Be specific, practical, and professional."
)


class RecommendationSummaryGenerator:
    """Generate an overall recommendation summary from all section evaluations."""

    async def generate(
        self,
        sections: List[SectionEvaluationDto],
        overall_score: float,
    ) -> str:
        """
        Generate a recommendation summary from section evaluations.

        Attempts LLM-based generation first; falls back to rule-based.

        Args:
            sections: List of section evaluations.
            overall_score: Overall project score.

        Returns:
            A 3–5 sentence recommendation summary string.
        """
        llm_result = await self._generate_llm_summary(sections, overall_score)
        if llm_result:
            return llm_result
        print(llm_result)
        logger.info("Falling back to rule-based recommendation summary")
        return self._generate_rule_based(sections, overall_score)

    # ── LLM generation ──────────────────────────────────────────────────────

    async def _generate_llm_summary(
        self,
        sections: List[SectionEvaluationDto],
        overall_score: float,
    ) -> Optional[str]:
        """
        Attempt to generate the recommendation summary via the local LLM.

        Args:
            sections: List of section evaluations.
            overall_score: Overall project score.

        Returns:
            A plain-text summary string on success, None on failure.
        """
        from app.modules.evaluation.services.llm_client import get_llm_client

        client = get_llm_client()
        prompt = self._build_prompt(sections, overall_score)

        try:
            response = await client.generate(
                prompt=prompt, system_prompt=_SYSTEM_PROMPT
            )
            if response:
                summary = response.strip()
                if summary:
                    logger.info("LLM generated recommendation summary successfully")
                    return summary
        except Exception as e:
            logger.warning(f"LLM recommendation summary generation failed: {e}")

        return None

    def _build_prompt(
        self,
        sections: List[SectionEvaluationDto],
        overall_score: float,
    ) -> str:
        """
        Build the prompt by collecting all recommendations from every section.

        Args:
            sections: List of section evaluations.
            overall_score: Overall project score.

        Returns:
            Formatted prompt string.
        """
        lines: List[str] = [
            f"Overall Score: {overall_score:.1f}/100\n",
            "Section Recommendations:",
        ]

        for section in sections:
            lines.append(
                f"\n[{section.section_name}] (Rating: {section.success_label})"
            )
            if not section.recommendations:
                lines.append("  - No recommendations.")
                continue
            for rec in section.recommendations:
                lines.append(f"  Recommendation: {rec.title} ({rec.impact_level})")
                lines.append(f"    {rec.description}")
                for item in rec.action_items:
                    lines.append(f"    • {item.description}")

        lines.append(
            "\nBased on the section scores and recommendations above, "
            "write a 3–5 sentence overall recommendation summary for the evaluating committee."
        )
        return "\n".join(lines)

    # ── Rule-based fallback ──────────────────────────────────────────────────

    def _generate_rule_based(
        self,
        sections: List[SectionEvaluationDto],
        overall_score: float,
    ) -> str:
        """
        Rule-based fallback: produce a recommendation summary from scores alone.

        Args:
            sections: List of section evaluations.
            overall_score: Overall project score.

        Returns:
            A recommendation summary string.
        """
        if overall_score >= SCORE_THRESHOLDS.likely_successful:
            return "The project demonstrates strong potential and is likely to succeed. It is recommended for approval with continued monitoring and support."
        elif overall_score >= SCORE_THRESHOLDS.moderate_risk:
            return "The project shows promise but carries moderate risk. Addressing the identified areas for improvement is advised before final approval."
        elif overall_score >= SCORE_THRESHOLDS.at_risk:
            return "The project is at risk and requires substantial revisions to key areas before it can be considered for approval."
        else:
            low_scoring = [
                s
                for s in sections
                if s._success_score < SCORE_THRESHOLDS.low_scoring_section
            ]
            if low_scoring:
                areas = ", ".join([s.section_name for s in low_scoring[:3]])
                return (
                    f"The project requires significant improvements in: {areas}. "
                    "Recommend substantial revisions before resubmission."
                )
            return "The project needs comprehensive improvements across multiple areas before it can be recommended for approval."

    @staticmethod
    def _collect_all_recommendations(
        sections: List[SectionEvaluationDto],
    ) -> List[RecommendationDto]:
        """
        Collect all recommendations across every section.

        Args:
            sections: List of section evaluations.

        Returns:
            Flat list of all RecommendationDto objects.
        """
        return [rec for section in sections for rec in section.recommendations]
