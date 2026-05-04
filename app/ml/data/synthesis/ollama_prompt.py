"""Prompt building for Ollama-powered weak proposal generation."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def build_scenario_sketch(ctx: dict) -> str:
    """Build a short seed story for the model using per-row context."""
    if not ctx:
        return ""

    return (
        f"This proposal is for a {ctx.get('sector', 'business')} located in "
        f"Brgy. {ctx.get('barangay', 'Poblacion')}, {ctx.get('municipality', 'Iloilo City')}. "
        f"They produce {ctx.get('product_name', 'products')} using {ctx.get('raw_material', 'raw materials')}. "
        f"They currently have {ctx.get('worker_count', 2)} workers. "
        f"Their main problem is: {ctx.get('specific_problem', 'low production capacity')}. "
        f"They want to acquire a {ctx.get('equipment_type', 'new equipment')} to solve this."
    )


def build_proposal_prompt(reference_row: pd.Series, context: dict | None = None) -> str:
    """Build structured prompt for weak proposal generation.

    Args:
        reference_row: A pandas Series containing reference proposal data with
            sector, profit_status, organization_type, and enterprise_type fields.

    Returns:
        A formatted prompt string for the Ollama model.
    """
    style_hints = {
        "sector": str(reference_row.get("sector", "Unknown")),
        "profit_status": str(reference_row.get("profit_status", "profit")),
        "organization_type": str(reference_row.get("organization_type", "single")),
        "enterprise_type": str(reference_row.get("enterprise_type", "micro")),
        "status_of_refund": str(
            reference_row.get("status_of_refund", "delayed refund")
        ),
    }

    # Each aspect value is a single long string that concatenates all sub-sections
    # in order, exactly matching how real proposal CSVs are structured.
    # Weak data still follows the sub-section labels (a., b., c., ...) but with
    # vague claims, missing numbers, generic filler, and incomplete sub-sections.
    # Structural descriptors instead of explicit strings to prevent cloning
    output_schema = {
        "status_of_refund": style_hints["status_of_refund"],
        "profit_status": style_hints["profit_status"],
        "organization_type": style_hints["organization_type"],
        "enterprise_type": style_hints["enterprise_type"],
        "sector": style_hints["sector"],
        "years_operated": 1,
        "total_workers": 2,
        "ifund": 0,
        "total_project_cost": 0,
        "proponent_equity": 0,
        "marketing_aspect": (
            "a. market situation: describe demand with 2-3 specific facts relevant to the sector; "
            "b. product specifications and price: include a plain-text price table (product name / packaging / retail price); "
            "c. distribution channel: name the actual channel(s) used; "
            "d. competitors: name at least one specific competitor; "
            "e. existing problems: cite one concrete operational problem; "
            "f. market plans/strategies: one actionable plan with a rough timeline."
        ),
        "technological_aspect": (
            "a. production process: briefly summarize the manual process without a formal diagram; "
            "b. existing production equipment: list basic tools used currently; "
            "c. technical constraints and proposed s&t intervention: state the constraint, the proposed equipment, and expected impact; "
            "d. cost and specification of s&t intervention related equipment: provide a plain-text table with qty, unit cost, and total cost; "
            "e. list of equipment fabricators: state that no fabricator is identified or name a generic local one; "
            "f. schedule of activities: state a vague schedule; "
            "g. expected output/impact: mention increased production output."
        ),
        "financial_aspect": (
            "a. financial capacity: mention limited personal capital and lack of audited statements; "
            "b. financial constraints: state lack of funds for equipment; "
            "c. cash flow/financial statement: state it is not provided; "
            "d. budgetary requirement: provide an inline text table with setup share, cooperator share, and total; "
            "e. proposed refund schedule: mention a generic 3-year term without specific amounts."
        ),
        "management_aspect": (
            "1. organizational chart: state the owner manages everything, no formal chart; "
            "2. skills and expertise of employee: mention basic skills and no formal training; "
            "3. compensation: mention daily wages without exact rates; "
            "plant site or location: mention production is at owner's residence; "
            "capacity, volume and cost of production: state volume is not quantified; "
            "raw materials used and sources: mention local suppliers without naming them."
        ),
        "environmental_aspect": (
            "a. volume of waste generated monthly: state waste is minimal; "
            "b. kinds of wastes: list 1-2 generic waste types for this sector; "
            "c. method of disposal: mention following local ordinances."
        ),
        "socio_economic_aspect": (
            "State that the project will generate employment and improve livelihood for the owner and community, without specific numbers."
        ),
    }

    instructions = (
        "You are generating ONE synthetic SETUP Project Proposal data row as a strict JSON object. "
        "IMPORTANT — format rule: each aspect field must be a SINGLE long string that concatenates "
        "all its sub-sections in order, exactly as they appear in a real scanned proposal CSV. "
        "Use lowercase, no markdown, no bullet symbols — just plain running text with sub-section "
        "labels inline (e.g. 'a. market situation, product demand and supply ... b. product specifications ...'). "
        "Where a sub-section normally contains a table (product price list, budget breakdown, refund schedule), "
        "render it as flat inline text with column headers and rows separated by spaces, as it would appear "
        "after PDF extraction (e.g. 'product name packaging characteristics retail price php item1 by packs sweet 35.00 ...'). "
        "The proposal should be LOW to MEDIUM viability: use vague narratives, missing quantitative data, "
        "generic claims, short or skipped sub-sections, and no supporting evidence. "
        "Do NOT produce a high-quality, well-supported proposal. "
        f"{build_scenario_sketch(context or {})}\n"
        f"Match the domain/sector style of this reference firm: {json.dumps(style_hints)}. "
        "Return ONLY a valid JSON object with exactly these keys and no extra keys. "
        f"Use these as structural templates (replace bracketed placeholders with realistic weak content):\n"
        f"{json.dumps(output_schema, indent=2)}"
    )

    return instructions
