"""
AI Summary Generator
Generates AI analysis summaries from evaluation results.
Uses the Ollama LLM when available, falls back to rule-based generation.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from app.modules.evaluation.constants import SCORE_THRESHOLDS, SectionIds
from app.modules.evaluation.dto import AnalysisSummaryDto, SectionEvaluationDto

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a DOST (Department of Science and Technology) project evaluation analyst. "
    "Given the results of a multi-section project proposal evaluation, produce a concise "
    "executive summary. Return ONLY a JSON object with exactly three string keys: "
    '"strengths" (highlight what the project does well), '
    '"areas_for_attention" (identify weaknesses and what needs improvement), '
    '"market_assessment" (assess market readiness and economic viability). '
    "Each value should be 1–3 sentences. Be specific, practical, and professional."
)


class AiSummaryGenerator:
    """Generate AI analysis summaries from evaluation results."""

    async def generate(
        self, sections: List[SectionEvaluationDto], overall_score: float
    ) -> AnalysisSummaryDto:
        """
        Generate AI analysis summary from section evaluations.

        Attempts LLM-based generation first; falls back to rule-based.

        Args:
            sections: List of section evaluations.
            overall_score: Overall project score.

        Returns:
            AnalysisSummaryDto with strengths, areas for attention, and market assessment.
        """
        llm_result = await self._generate_llm_summary(sections, overall_score)
        if llm_result:
            return llm_result

        return AnalysisSummaryDto(
            strengths=self._identify_strengths(sections, overall_score),
            areas_for_attention=self._identify_areas_for_attention(
                sections, overall_score
            ),
            market_assessment=self._generate_market_assessment(sections, overall_score),
        )

    # ── LLM generation ──────────────────────────────────────────────────────

    async def _generate_llm_summary(
        self, sections: List[SectionEvaluationDto], overall_score: float
    ) -> Optional[AnalysisSummaryDto]:
        """
        Attempt to generate the summary via Ollama LLM.

        Args:
            sections: List of section evaluations.
            overall_score: Overall project score.

        Returns:
            AnalysisSummaryDto on success, None on failure / unavailability.
        """
        from app.modules.evaluation.services.llm_client import get_llm_client

        client = get_llm_client()
        prompt = self._build_prompt(sections, overall_score)

        try:
            response = await client.generate(
                prompt=prompt, system_prompt=_SYSTEM_PROMPT
            )
            if response:
                parsed = self._parse_llm_response(response)
                if parsed:
                    logger.info("LLM generated analysis summary successfully")
                    return parsed
        except Exception as e:
            logger.warning(f"LLM summary generation failed: {e}")

        return None

    def _build_prompt(
        self, sections: List[SectionEvaluationDto], overall_score: float
    ) -> str:
        """Build a concise prompt summarising all section scores and insights."""
        lines: List[str] = [f"Overall Score: {overall_score:.1f}/100\n", "Sections:"]
        for s in sections:
            insight = s.explanation.key_insights or "No insight available"
            lines.append(
                f"  - {s.section_name}: {s.success_label} ({s._success_score:.1f}/100) — {insight}"
            )
        lines.append(
            "\nGenerate a concise executive summary for this project evaluation."
        )
        return "\n".join(lines)

    def _parse_llm_response(self, response: str) -> Optional[AnalysisSummaryDto]:
        """
        Parse the LLM JSON response into an AnalysisSummaryDto.

        Args:
            response: Raw LLM response string.

        Returns:
            AnalysisSummaryDto on success, None if parsing fails.
        """
        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            if start == -1 or end == 0:
                return None

            data: Dict[str, Any] = json.loads(response[start:end])

            strengths = data.get("strengths", "").strip()
            areas = data.get("areas_for_attention", "").strip()
            market = data.get("market_assessment", "").strip()

            if not (strengths and areas and market):
                return None

            return AnalysisSummaryDto(
                strengths=strengths,
                areas_for_attention=areas,
                market_assessment=market,
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.debug(f"Failed to parse LLM summary response: {e}")
            return None

    # ── Rule-based fallbacks ─────────────────────────────────────────────────

    def _identify_strengths(
        self, sections: List[SectionEvaluationDto], overall_score: float
    ) -> str:
        """
        Rule-based fallback: identify project strengths from high-scoring sections.

        Args:
            sections: List of section evaluations.
            overall_score: Overall project score.

        Returns:
            Summary of project strengths.
        """
        strengths = []

        # Overall assessment
        if overall_score >= SCORE_THRESHOLDS.exceptional_quality:
            strengths.append("This project demonstrates exceptional overall quality")
        elif overall_score >= SCORE_THRESHOLDS.strong_potential:
            strengths.append("The project shows strong potential across multiple areas")
        elif overall_score >= SCORE_THRESHOLDS.solid_foundation:
            strengths.append(
                "The project has a solid foundation with several strong aspects"
            )

        # Identify high-scoring sections
        high_performers = [
            s for s in sections if s._success_score >= SCORE_THRESHOLDS.high_performer
        ]

        for section in high_performers:
            # Use key_insights from explanation
            key_insight = section.explanation.key_insights
            if key_insight:
                section_desc = f"{section.section_name}: {key_insight}"
                strengths.append(section_desc)

        if not strengths:
            strengths.append("The project has potential that can be developed further")

        return ". ".join(strengths) + "."

    def _identify_areas_for_attention(
        self, sections: List[SectionEvaluationDto], overall_score: float
    ) -> str:
        """
        Rule-based fallback: identify areas needing attention from low-scoring sections.

        Args:
            sections: List of section evaluations.
            overall_score: Overall project score.

        Returns:
            Summary of areas needing improvement.
        """
        areas = []

        # Overall assessment
        if overall_score < SCORE_THRESHOLDS.solid_foundation:
            areas.append(
                "The project requires significant improvements to meet success criteria"
            )
        elif overall_score < SCORE_THRESHOLDS.strong_potential:
            areas.append("Several aspects of the project need strengthening")

        # Identify low-scoring sections
        low_performers = sorted(
            [s for s in sections if s._success_score < SCORE_THRESHOLDS.low_performer],
            key=lambda x: x._success_score,
        )

        for section in low_performers:
            # Get top recommendations
            if section.recommendations:
                top_rec = section.recommendations[0]
                top_actions = [item.description for item in top_rec.action_items[:2]]
                if top_actions:
                    section_desc = f"{section.section_name}: {', '.join(top_actions)}"
                    areas.append(section_desc)

        if not areas:
            areas.append(
                "The project maintains good standards across all evaluated areas. Continue monitoring and refining as needed"
            )

        return ". ".join(areas) + "."

    def _generate_market_assessment(
        self, sections: List[SectionEvaluationDto], overall_score: float
    ) -> str:
        """
        Rule-based fallback: generate market assessment based on financial section score.

        Args:
            sections: List of section evaluations.
            overall_score: Overall project score.

        Returns:
            Market assessment summary.
        """
        # Note: Market assessment is now based on Financial Capacity and overall evaluation
        financial_section = next(
            (s for s in sections if s.section_id == SectionIds.FINANCIAL),
            None,
        )

        assessment_parts = []

        # Financial market readiness
        if financial_section:
            if financial_section._success_score >= SCORE_THRESHOLDS.high_performer:
                assessment_parts.append(
                    "Financial structure indicates strong market readiness with appropriate funding balance and sound economic viability"
                )
            elif financial_section._success_score >= SCORE_THRESHOLDS.solid_foundation:
                assessment_parts.append(
                    "Financial planning is acceptable but could be optimized for better market positioning and economic sustainability"
                )
            else:
                assessment_parts.append(
                    "Financial structure requires adjustments to ensure market competitiveness and economic viability"
                )

        # Overall market outlook
        if overall_score >= SCORE_THRESHOLDS.high_performer:
            assessment_parts.append(
                "Overall market outlook is positive with good potential for success"
            )
        elif overall_score >= SCORE_THRESHOLDS.solid_foundation:
            assessment_parts.append(
                "Market potential exists but depends on addressing identified gaps"
            )
        else:
            assessment_parts.append(
                "Market success will require significant improvements in strategic planning"
            )

        if not assessment_parts:
            assessment_parts.append(
                "Insufficient data for comprehensive market assessment. Recommend providing detailed market analysis"
            )

        return ". ".join(assessment_parts) + "."

    def _is_positive_factor(self, factor: str) -> bool:
        """
        Determine if a factor is positive

        Args:
            factor: Factor description

        Returns:
            True if factor is positive, False otherwise
        """
        positive_keywords = [
            "strong",
            "comprehensive",
            "detailed",
            "optimal",
            "extensive",
            "good",
            "adequate",
            "clear",
            "well",
            "solid",
            "large",
            "medium",
        ]

        factor_lower = factor.lower()
        return any(keyword in factor_lower for keyword in positive_keywords)
