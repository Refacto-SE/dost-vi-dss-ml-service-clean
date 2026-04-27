"""Prompt building for Ollama-powered weak proposal generation."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def build_proposal_prompt(reference_row: pd.Series) -> str:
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
    }

    # Each aspect value is a single long string that concatenates all sub-sections
    # in order, exactly matching how real proposal CSVs are structured.
    # Weak data still follows the sub-section labels (a., b., c., ...) but with
    # vague claims, missing numbers, generic filler, and incomplete sub-sections.
    output_schema = {
        "status_of_refund": "Delayed Refund",
        "profit_status": style_hints["profit_status"],
        "organization_type": style_hints["organization_type"],
        "enterprise_type": style_hints["enterprise_type"],
        "sector": style_hints["sector"],
        "years_operated": 1,
        "total_workers": 2,
        "ifund": 0,
        "total_project_cost": 0,
        "proponent_equity": 0,
        # Sub-sections: a. market situation, product demand and supply
        #               b. product specifications and product price (include a simple table as text)
        #               c. distribution channel
        #               d. competitors
        #               e. existing problems
        #               f. market plans/strategies
        "marketing_aspect": (
            "a. market situation, product demand and supply "
            "there is a growing demand for {sector} products in the local area. "
            "the firm believes that their products are well accepted by the community. "
            "no formal market study or survey was conducted to validate this claim. "
            "the company has been operating for a short period and is still building its customer base. "
            "competition in the area is present but not specifically identified. "
            "b. product specifications and product price "
            "product name packaging characteristics retail price php "
            "[product 1] by packs good quality affordable "
            "[product 2] by packs good quality affordable "
            "specific prices and packaging details are to be finalized. "
            "c. distribution channel "
            "products are sold directly to walk-in customers at the production site. "
            "no formal distribution network is established. "
            "d. competitors "
            "there are other businesses in the area offering similar products. "
            "specific competitors are not named. "
            "e. existing problems "
            "the firm faces difficulties in production capacity and product presentation. "
            "f. market plans/strategies "
            "the firm plans to improve packaging and expand to nearby markets in the future. "
            "no detailed marketing timeline or budget is provided."
        ),
        # Sub-sections: a. production process (process flow, material balance)
        #               b. existing production equipment
        #               c. technical constraints and proposed s&t intervention (as inline table text)
        #               d. cost and specification of s&t intervention related equipment (as inline table text)
        #               e. list of equipment fabricators
        #               f. schedule of activities
        #               g. expected output/impact
        "technological_aspect": (
            "a. production process "
            "the production follows a basic manual process. raw materials are prepared and processed by hand. "
            "no formal process flow diagram is attached. material balance is not computed. "
            "b. existing production equipment "
            "the firm uses basic tools and equipment. no equipment list with specifications is provided. "
            "c. technical constraints on the production line and proposed s&t intervention "
            "process/existing problem: manual process slows production. "
            "proposed s&t intervention: acquisition of equipment to improve output. "
            "proposed s&t intervention related equipment: to be determined. "
            "impact of proposed s&t intervention: increased production volume. "
            "proposed skills upgrading/technical trainings: basic equipment operation training. "
            "d. cost and specification of s&t intervention related equipment "
            "s&t intervention related equipment/specifications qty unit cost cost "
            "[equipment item] 1 [amount] [amount] "
            "total [amount] "
            "e. list of equipment fabricators "
            "no fabricator identified. "
            "f. schedule of activities "
            "activities will commence upon fund release. no detailed gantt chart provided. "
            "g. expected output/impact "
            "the firm expects to increase production output and improve product quality."
        ),
        # Sub-sections: a. financial capacity
        #               b. financial constraints
        #               c. cash flow/financial statement
        #               d. budgetary requirement (as inline table text with setup vs cooperator share)
        #               e. proposed refund schedule (3 years)
        "financial_aspect": (
            "a. financial capacity "
            "the proponent has limited personal capital to support the project. "
            "no audited financial statements or income tax returns are attached. "
            "b. financial constraints "
            "the firm lacks sufficient funds to acquire the needed equipment on its own. "
            "access to formal credit is limited. "
            "c. cash flow/financial statement "
            "projected cash flow is not provided. financial statements are unavailable. "
            "d. budgetary requirement "
            "item of expenditure qty unit cost setup cooperator total "
            "[equipment item] 1 [amount] [amount] 0 [amount] "
            "total [amount] 0 [amount] "
            "e. proposed refund schedule 3 years "
            "refund schedule will follow the terms set by setup. "
            "specific annual repayment amounts are not indicated."
        ),
        # Sub-sections: management/admin aspect covers:
        #   1. organizational chart  2. skills and expertise  3. compensation
        #   + plant site/location  + capacity/volume/cost of production  + raw materials and sources
        "management_aspect": (
            "1. organizational chart "
            "the owner serves as the general manager overseeing all operations. "
            "no formal organizational chart is attached. "
            "2. skills and expertise of employee "
            "workers have basic production skills. no formal training records are on file. "
            "3. compensation "
            "employees receive daily wages. exact compensation rates are not disclosed. "
            "plant site or location "
            "the production area is located at the owner's residence. no vicinity map is attached. "
            "capacity, volume and cost of production "
            "current production volume is not quantified. cost per unit is not computed. "
            "raw materials used and sources of raw material "
            "raw materials are sourced from local suppliers. specific suppliers are not named."
        ),
        # Sub-sections: a. volume of waste generated monthly
        #               b. kinds of wastes
        #               c. method of disposal
        "environmental_aspect": (
            "a. volume of waste generated monthly "
            "waste generated is minimal and not formally measured. "
            "b. kinds of wastes "
            "waste includes packaging scraps and organic by-products from production. "
            "c. method of disposal "
            "waste disposal follows local government ordinances. no specific waste management plan is provided."
        ),
        "socio_economic_aspect": (
            "the project is expected to generate additional employment in the local area. "
            "it will help improve the livelihood of the owner and a few community members. "
            "no specific beneficiary count or projected income improvement figures are provided."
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
        f"Match the domain/sector style of this reference firm: {json.dumps(style_hints)}. "
        "Return ONLY a valid JSON object with exactly these keys and no extra keys. "
        f"Use these as structural templates (replace bracketed placeholders with realistic weak content):\n"
        f"{json.dumps(output_schema, indent=2)}"
    )

    return instructions
