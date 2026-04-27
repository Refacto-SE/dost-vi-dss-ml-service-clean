from typing import Any, Dict, List

from app.modules.evaluation.dto import ActionItemDto, RecommendationDto


def generate_fallback_recommendations(
    data: Dict[str, Any], success_label: str
) -> List[RecommendationDto]:
    """Rule-based fallback recommendation generation."""
    marketing_aspect = data.get("marketing_aspect", "")
    marketing_lower = marketing_aspect.lower()

    action_items: List[ActionItemDto] = []
    order = 1

    if not marketing_aspect:
        action_items.extend(
            [
                ActionItemDto(
                    description="Develop and document a comprehensive marketing strategy",
                    display_order=order,
                ),
                ActionItemDto(
                    description="Conduct thorough market research",
                    display_order=order + 1,
                ),
                ActionItemDto(
                    description="Identify target customers and estimate market size",
                    display_order=order + 2,
                ),
            ]
        )
        order += 3
    elif len(marketing_aspect) < 500:
        action_items.append(
            ActionItemDto(
                description="Provide a more detailed competitive analysis",
                display_order=order,
            )
        )
        order += 1
        action_items.append(
            ActionItemDto(
                description="Expand on customer acquisition strategies",
                display_order=order,
            )
        )
        order += 1

    if (
        "target market" not in marketing_lower
        and "customer segment" not in marketing_lower
    ):
        action_items.append(
            ActionItemDto(
                description="Clearly define target market segments",
                display_order=order,
            )
        )
        order += 1

    if "competition" not in marketing_lower and "competitor" not in marketing_lower:
        action_items.append(
            ActionItemDto(
                description="Add a competitive landscape analysis",
                display_order=order,
            )
        )
        order += 1

    if "pricing" not in marketing_lower and "price" not in marketing_lower:
        action_items.append(
            ActionItemDto(
                description="Include a pricing strategy",
                display_order=order,
            )
        )
        order += 1

    if not action_items:
        return []

    return [
        RecommendationDto(
            category="Market Potential",
            impact_level="High Impact"
            if success_label.lower() == "low"
            else "Medium Impact",
            title="Marketing Strategy Enhancement",
            description="Strengthen marketing strategy and market analysis for better market positioning",
            display_order=1,
            action_items=action_items,
        )
    ]
