"""
Tests for the LLM extraction fallback.
All tests mock the LLM client—no actual Ollama instance required.
"""

import json
from typing import Any
from unittest.mock import MagicMock, patch


from app.ml.data.extraction.llm_extractors.llm_field_extractor import LLMFieldExtractor
from app.ml.data.extraction.llm_extractors.llm_extraction_client import (
    LLMExtractionClient,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_client(response: Any = None, available: bool = True) -> MagicMock:
    """Return a mock LLMExtractionClient that returns ``response`` from generate()."""
    client = MagicMock(spec=LLMExtractionClient)
    client.check_available.return_value = available
    client.generate.return_value = response
    return client


SAMPLE_TEXT = """
project title: Development of a Sustainable Fish Processing Plant
name of firm: Juan Dela Cruz Enterprises
established 2010
profit
single
micro
indirect/contract 5 10
setup: (PHP 1,500,000.00)
project cost: (PHP 3,000,000.00)
"""


# ===========================================================================
# LLMFieldExtractor Tests
# ===========================================================================


class TestLLMFieldExtractorPromptBuilding:
    """Verify that the prompt is correctly constructed."""

    def test_prompt_contains_missing_fields(self):
        client = make_client()
        extractor = LLMFieldExtractor(client=client)
        with patch.object(
            extractor, "_build_prompt", wraps=extractor._build_prompt
        ) as mock_build:
            extractor.extract_fields(
                {"project_title": None, "ifund": None}, SAMPLE_TEXT
            )
            mock_build.assert_called_once()
            fields = mock_build.call_args[0][0]
            assert "project_title" in fields
            assert "ifund" in fields
            assert "proponent_name" not in fields  # was not missing

    def test_prompt_truncates_long_text(self):
        client = make_client(response="{}")
        extractor = LLMFieldExtractor(client=client)
        long_text = "x" * 10_000
        prompt = extractor._build_prompt(["project_title"], long_text)
        # The truncated text should not exceed the limit + label overhead
        assert len(prompt) < 12_000

    def test_skips_when_no_missing_fields(self):
        client = make_client()
        extractor = LLMFieldExtractor(client=client)
        result = extractor.extract_fields({}, SAMPLE_TEXT)
        assert result == {}
        client.generate.assert_not_called()

    def test_skips_when_ollama_unavailable(self):
        client = make_client(available=False)
        extractor = LLMFieldExtractor(client=client)
        result = extractor.extract_fields({"project_title": None}, SAMPLE_TEXT)
        assert result == {"project_title": None}
        client.generate.assert_not_called()


class TestLLMFieldExtractorParsing:
    """Verify JSON parsing handles various LLM output formats."""

    def _extractor_with_response(self, response: str) -> LLMFieldExtractor:
        return LLMFieldExtractor(client=make_client(response=response))

    def test_parses_clean_json(self):
        response = json.dumps({"project_title": "My Project", "ifund": 1500000})
        extractor = self._extractor_with_response(response)
        result = extractor.extract_fields(
            {"project_title": None, "ifund": None}, SAMPLE_TEXT
        )
        assert result["project_title"] == "My Project"
        assert result["ifund"] == 1_500_000.0

    def test_parses_json_with_markdown_fences(self):
        response = '```json\n{"project_title": "Test"}\n```'
        extractor = self._extractor_with_response(response)
        result = extractor.extract_fields({"project_title": None}, SAMPLE_TEXT)
        assert result["project_title"] == "Test"

    def test_returns_none_for_null_values(self):
        response = json.dumps({"project_title": None})
        extractor = self._extractor_with_response(response)
        result = extractor.extract_fields({"project_title": None}, SAMPLE_TEXT)
        assert result["project_title"] is None

    def test_returns_none_for_malformed_json(self):
        extractor = self._extractor_with_response("Not JSON at all")
        result = extractor.extract_fields({"project_title": None}, SAMPLE_TEXT)
        assert result["project_title"] is None

    def test_returns_none_for_empty_response(self):
        extractor = self._extractor_with_response("")
        result = extractor.extract_fields({"project_title": None}, SAMPLE_TEXT)
        assert result == {"project_title": None}

    def test_extracts_json_embedded_in_text(self):
        """LLM sometimes adds prose before/after the JSON object."""
        response = 'Here is the extracted data: {"project_title": "Embedded"} end.'
        extractor = self._extractor_with_response(response)
        result = extractor.extract_fields({"project_title": None}, SAMPLE_TEXT)
        assert result["project_title"] == "Embedded"


class TestLLMFieldExtractorValidation:
    """Verify field type-coercion and enum validation."""

    def _result(self, fields: dict, response_data: dict) -> dict:
        response = json.dumps(response_data)
        extractor = LLMFieldExtractor(client=make_client(response=response))
        return extractor.extract_fields(fields, SAMPLE_TEXT)

    # -- Enum fields ----------------------------------------------------------

    def test_organization_type_valid(self):
        result = self._result(
            {"organization_type": None}, {"organization_type": "partnership"}
        )
        assert result["organization_type"] == "partnership"

    def test_organization_type_case_insensitive(self):
        result = self._result(
            {"organization_type": None}, {"organization_type": "Corporation"}
        )
        assert result["organization_type"] == "corporation"

    def test_organization_type_invalid_returns_none(self):
        result = self._result({"organization_type": None}, {"organization_type": "llc"})
        assert result["organization_type"] is None

    def test_profit_status_profit(self):
        result = self._result({"profit_status": None}, {"profit_status": "profit"})
        assert result["profit_status"] == "profit"

    def test_profit_status_non_profit_hyphenated(self):
        result = self._result({"profit_status": None}, {"profit_status": "Non-Profit"})
        assert result["profit_status"] == "non-profit"

    def test_enterprise_type_micro(self):
        result = self._result({"enterprise_type": None}, {"enterprise_type": "micro"})
        assert result["enterprise_type"] == "micro"

    def test_enterprise_type_invalid_returns_none(self):
        result = self._result({"enterprise_type": None}, {"enterprise_type": "large"})
        assert result["enterprise_type"] is None

    # -- Integer fields -------------------------------------------------------

    def test_years_operated_integer(self):
        result = self._result({"years_operated": None}, {"years_operated": 14})
        assert result["years_operated"] == 14

    def test_years_operated_string_digits(self):
        result = self._result({"years_operated": None}, {"years_operated": "14 years"})
        assert result["years_operated"] == 14

    def test_total_workers_integer(self):
        result = self._result({"total_workers": None}, {"total_workers": 50})
        assert result["total_workers"] == 50

    # -- Float/currency fields ------------------------------------------------

    def test_ifund_numeric(self):
        result = self._result({"ifund": None}, {"ifund": 1500000})
        assert result["ifund"] == 1_500_000.0

    def test_ifund_formatted_string(self):
        result = self._result({"ifund": None}, {"ifund": "1,500,000.00"})
        assert result["ifund"] == 1_500_000.0

    def test_total_project_cost_numeric(self):
        result = self._result(
            {"total_project_cost": None}, {"total_project_cost": 3000000}
        )
        assert result["total_project_cost"] == 3_000_000.0

    # -- String fields --------------------------------------------------------

    def test_project_title_stripped(self):
        result = self._result(
            {"project_title": None}, {"project_title": "  My Title  "}
        )
        assert result["project_title"] == "My Title"

    def test_project_title_too_short_returns_none(self):
        result = self._result({"project_title": None}, {"project_title": "Hi"})
        assert result["project_title"] is None


class TestLLMFieldExtractorIntegration:
    """Integration-style tests verifying only missing fields are queried."""

    def test_only_missing_fields_are_sent(self):
        """Verify the prompt only requests the fields that are actually None."""
        client = make_client(response=json.dumps({"ifund": 1500000}))
        extractor = LLMFieldExtractor(client=client)

        # Only ifund is missing; other fields already have values
        result = extractor.extract_fields({"ifund": None}, SAMPLE_TEXT)

        assert result == {"ifund": 1_500_000.0}
        assert "project_title" not in result  # was not in missing_fields

    def test_multiple_fields_recovered_in_one_call(self):
        response = json.dumps(
            {
                "project_title": "A Great Project",
                "profit_status": "profit",
                "enterprise_type": "small",
            }
        )
        client = make_client(response=response)
        extractor = LLMFieldExtractor(client=client)

        result = extractor.extract_fields(
            {"project_title": None, "profit_status": None, "enterprise_type": None},
            SAMPLE_TEXT,
        )

        assert result["project_title"] == "A Great Project"
        assert result["profit_status"] == "profit"
        assert result["enterprise_type"] == "small"
        client.generate.assert_called_once()  # single LLM call


# ===========================================================================
# LLMExtractionClient Tests (unit-only, no network)
# ===========================================================================


class TestLLMExtractionClientAvailabilityCache:
    """Verify TTL caching behaviour of check_available."""

    def test_caches_available_result(self):
        client = LLMExtractionClient()
        with patch.object(client, "is_available", return_value=True) as mock_avail:
            r1 = client.check_available()
            r2 = client.check_available()
            assert r1 is True
            assert r2 is True
            mock_avail.assert_called_once()  # second call should use cache

    def test_reset_forces_recheck(self):
        client = LLMExtractionClient()
        with patch.object(client, "is_available", return_value=True) as mock_avail:
            client.check_available()
            client.reset_availability()
            client.check_available()
            assert mock_avail.call_count == 2
