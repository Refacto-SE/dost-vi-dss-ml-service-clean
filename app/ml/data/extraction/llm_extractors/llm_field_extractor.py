"""
LLM Field Extractor
Extracts multiple document fields in a single batched LLM call when regex
extraction returns None for any of the initial-page fields.
"""

import json
import logging
import re
from typing import Any, Optional

from app.core.config import settings
from .llm_extraction_client import LLMExtractionClient, get_extraction_llm_client

logger = logging.getLogger(__name__)

# Field definitions: field_name -> (description, type_hint)
FIELD_DEFINITIONS: dict[str, tuple[str, str]] = {
    "project_title": (
        "The title of the project proposal",
        "string",
    ),
    "proponent_name": (
        "The name of the proponent, firm, or enterprise submitting the proposal",
        "string",
    ),
    "years_operated": (
        "Number of years the business has been operating (calculate from year established if given)",
        "integer",
    ),
    "total_workers": (
        "Total number of workers/employees (look near 'indirect/contract' or 'total workers')",
        "integer",
    ),
    "ifund": (
        "The SETUP/IFUND/I-Fund/amount requested from DOST in Philippine Peso (PHP)",
        "number",
    ),
    "total_project_cost": (
        "Total project cost in Philippine Peso (PHP)",
        "number",
    ),
    "organization_type": (
        'Type of organization — must be exactly one of: "single", "partnership", "cooperative", "corporation"',
        "string",
    ),
    "profit_status": (
        'Profit status — must be exactly one of: "profit", "non-profit"',
        "string",
    ),
    "enterprise_type": (
        'Enterprise size — must be exactly one of: "micro", "small", "medium"',
        "string",
    ),
}

# Valid enum values for constrained fields
VALID_VALUES: dict[str, set[str]] = {
    "organization_type": {"single", "partnership", "cooperative", "corporation"},
    "profit_status": {"profit", "non-profit"},
    "enterprise_type": {"micro", "small", "medium"},
}

SYSTEM_PROMPT = (
    "You are a precise document data extractor. "
    "Extract information from proposal document text and return ONLY valid JSON. "
    "Do not explain your answer. Do not add markdown fences. "
    "Return null for any field you cannot confidently find in the text."
)


class LLMFieldExtractor:
    """Extracts missing document fields via a single batched LLM call.

    Usage::

        extractor = LLMFieldExtractor()
        missing = {"project_title": None, "ifund": None}
        filled = extractor.extract_fields(missing, initial_pages_text)
    """

    def __init__(self, client: Optional[LLMExtractionClient] = None):
        self._client = client or get_extraction_llm_client()

    def extract_fields(
        self,
        missing_fields: dict[str, None],
        text: str,
    ) -> dict[str, Any]:
        """Run LLM extraction for all fields that are None.

        Args:
            missing_fields: Dict mapping field names to None (the fields to attempt).
            text: Raw text from pages 0–3 of the document.

        Returns:
            Dict mapping field names to extracted values (or None if not found).
            Only the keys originally in ``missing_fields`` are returned.
        """
        if not missing_fields:
            return {}

        if not self._client.check_available():
            logger.warning("LLM extraction skipped — Ollama unavailable")
            return {k: None for k in missing_fields}

        prompt = self._build_prompt(list(missing_fields.keys()), text)
        logger.debug(
            "Sending LLM extraction prompt for fields: %s", list(missing_fields.keys())
        )

        raw_response = self._client.generate(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0,
            max_tokens=512,
        )

        if not raw_response:
            logger.warning("LLM extraction returned empty response")
            return {k: None for k in missing_fields}

        parsed = self._parse_response(raw_response)
        validated = self._validate_and_coerce(parsed, list(missing_fields.keys()))

        recovered = [k for k, v in validated.items() if v is not None]
        if recovered:
            logger.info("LLM fallback recovered field(s): %s", recovered)
        else:
            logger.debug("LLM fallback could not recover any fields")

        return validated

    # ── Private helpers ───────────────────────────────────────────────────

    def _build_prompt(self, fields: list[str], text: str) -> str:
        """Build a structured extraction prompt for the given fields."""
        max_len = settings.llm_prompt_truncation_length
        truncated_text = text[:max_len]
        if len(text) > max_len:
            truncated_text += "\n[...text truncated...]"

        field_lines = []
        for field in fields:
            if field in FIELD_DEFINITIONS:
                description, type_hint = FIELD_DEFINITIONS[field]
                field_lines.append(f'  "{field}": {description} ({type_hint})')

        fields_block = "\n".join(field_lines)

        return (
            f"Extract the following fields from the proposal document text below.\n"
            f"Return ONLY a JSON object with these keys. Use null for any field you cannot find.\n\n"
            f"Fields to extract:\n"
            f"{{\n{fields_block}\n}}\n\n"
            f"Document text:\n"
            f"{truncated_text}"
        )

    def _parse_response(self, response: str) -> dict[str, Any]:
        """Parse the LLM JSON response, handling common formatting issues."""
        # Strip markdown code fences if present
        cleaned = re.sub(r"```(?:json)?\s*", "", response).strip()
        cleaned = re.sub(r"```\s*$", "", cleaned).strip()

        # Find JSON object boundaries
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        if start == -1 or end == 0:
            logger.warning("LLM response contains no JSON object: %r", response[:200])
            return {}

        json_str = cleaned[start:end]
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning(
                "Failed to parse LLM JSON response: %s | raw: %r", e, json_str[:300]
            )
            return {}

    def _validate_and_coerce(
        self,
        parsed: dict[str, Any],
        fields: list[str],
    ) -> dict[str, Any]:
        """Type-coerce and validate parsed values against field constraints."""
        result: dict[str, Any] = {}

        for field in fields:
            value = parsed.get(field)

            if value is None:
                result[field] = None
                continue

            try:
                coerced = self._coerce_field(field, value)
            except (ValueError, TypeError) as e:
                logger.debug(
                    "LLM value coercion failed for '%s': %s (raw=%r)", field, e, value
                )
                coerced = None

            result[field] = coerced

        return result

    def _coerce_field(self, field: str, value: Any) -> Any:
        """Coerce a raw LLM value to the expected Python type for this field."""
        # Enum-constrained fields
        if field in VALID_VALUES:
            normalized = str(value).strip().lower()
            # Attempt fuzzy match for slight LLM deviations (e.g. "Non-Profit" → "non-profit")
            if normalized in VALID_VALUES[field]:
                return normalized
            # Try prefix match as a lenient fallback
            for valid in VALID_VALUES[field]:
                if normalized.startswith(valid) or valid.startswith(normalized):
                    return valid
            logger.debug(
                "LLM value '%s' not in valid set for '%s': %s",
                value,
                field,
                VALID_VALUES[field],
            )
            return None

        # Integer fields
        if field in {"years_operated", "total_workers"}:
            # Strip non-numeric characters before converting
            numeric_str = re.sub(r"[^\d]", "", str(value))
            if not numeric_str:
                return None
            return int(numeric_str)

        # Float/currency fields
        if field in {"ifund", "total_project_cost"}:
            numeric_str = re.sub(r"[^\d.]", "", str(value).replace(",", ""))
            if not numeric_str:
                return None
            return float(numeric_str)

        # String fields (project_title, proponent_name)
        cleaned = str(value).strip()
        if 2 < len(cleaned) < 500:
            return cleaned
        return None
