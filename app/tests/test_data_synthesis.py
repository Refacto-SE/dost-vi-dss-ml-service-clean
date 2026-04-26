"""Tests for synthetic data generation pipeline."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
import pandas as pd

from app.core.config import settings
from app.ml.data.synthesis.config import SynthesisConfig
from app.ml.data.synthesis.degrader import TextDegrader
from app.ml.data.synthesis.ollama_generator import OllamaGenerator
from app.ml.data.synthesis.synthesizer import DataSynthesizer


@pytest.fixture
def sample_high_df() -> pd.DataFrame:
    """Create minimal high-viability seed rows with full expected schema."""
    target_columns = [f"target_{aspect}" for aspect in settings.EXPECTED_ASPECTS]

    rows = []
    for idx in range(3):
        row = {
            "rate_of_refund": 98.0,
            "status_of_refund": "Graduated",
            "profit_status": "profit",
            "organization_type": "single",
            "enterprise_type": "micro",
            "sector": "Food Processing",
            "years_operated": 12.0,
            "total_workers": 18.0,
            "ifund": 1_500_000.0,
            "total_project_cost": 3_000_000.0,
            "proponent_equity": 1_500_000.0,
        }

        for aspect in settings.EXPECTED_ASPECTS:
            row[f"{aspect}_aspect"] = (
                f"{aspect} strategy paragraph {idx}. "
                "This is a detailed narrative with measurable commitments and timelines. "
                "The company provides concrete implementation details."
            )

        for target_col in target_columns:
            row[target_col] = "high"

        rows.append(row)

    return pd.DataFrame(rows)


def test_text_degrader_produces_low_medium_targets(
    sample_high_df: pd.DataFrame,
) -> None:
    """TextDegrader should output schema-complete synthetic low/medium rows."""
    target_columns = [f"target_{aspect}" for aspect in settings.EXPECTED_ASPECTS]

    degrader = TextDegrader(seed=12)
    result = degrader.generate(
        seed_pool=sample_high_df,
        num_rows=8,
        target_columns=target_columns,
    )

    assert len(result) == 8
    assert "_synthetic" in result.columns
    assert result["_synthetic"].astype(bool).all()

    for target_col in target_columns:
        assert set(result[target_col].dropna().unique()) <= {"low", "medium"}

    # Label and rate range must align.
    for _, row in result.iterrows():
        label = row[target_columns[0]]
        rate = float(row["rate_of_refund"])
        if label == "low":
            assert 0.0 <= rate < 60.0
        else:
            assert 60.0 <= rate < 95.0


def test_degraded_text_is_shorter_and_modified(sample_high_df: pd.DataFrame) -> None:
    """Degraded row text should be visibly shortened/corrupted vs original."""
    target_columns = [f"target_{aspect}" for aspect in settings.EXPECTED_ASPECTS]
    source_row = sample_high_df.iloc[0]

    degrader = TextDegrader(seed=99)
    degraded = degrader.generate(
        seed_pool=sample_high_df.iloc[[0]],
        num_rows=1,
        target_columns=target_columns,
    ).iloc[0]

    original_text = str(source_row["marketing_aspect"])
    degraded_text = str(degraded["marketing_aspect"])
    assert degraded_text != original_text
    assert len(degraded_text) < len(original_text)

    changed_aspects = [
        aspect
        for aspect in settings.EXPECTED_ASPECTS
        if str(degraded[f"{aspect}_aspect"]) != str(source_row[f"{aspect}_aspect"])
    ]
    assert changed_aspects, "Expected at least one aspect text to be modified"


def test_ollama_generator_prompt_and_payload_with_mocked_http(
    sample_high_df: pd.DataFrame,
) -> None:
    """OllamaGenerator should send a weak-proposal JSON prompt and parse output."""
    target_columns = [f"target_{aspect}" for aspect in settings.EXPECTED_ASPECTS]
    config = SynthesisConfig(seed=7)

    llm_json = {
        "status_of_refund": "Delayed Refund",
        "profit_status": "profit",
        "organization_type": "single",
        "enterprise_type": "micro",
        "sector": "Food Processing",
        "years_operated": 1,
        "total_workers": 2,
        "ifund": 0,
        "total_project_cost": 0,
        "proponent_equity": 0,
        "marketing_aspect": "generic market claims with no metrics",
        "technological_aspect": "not available",
        "financial_aspect": "missing details",
        "management_aspect": "very short plan",
        "socio_economic_aspect": "minimal impact statement",
        "environmental_aspect": "not available",
    }

    with patch(
        "app.ml.data.synthesis.ollama_generator.httpx.Client"
    ) as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_client

        mock_client.get.return_value = MagicMock(status_code=200)
        mock_generate_response = MagicMock()
        mock_generate_response.raise_for_status.return_value = None
        mock_generate_response.json.return_value = {"response": json.dumps(llm_json)}
        mock_client.post.return_value = mock_generate_response

        generator = OllamaGenerator(config=config, seed=11)
        result = generator.generate_rows(sample_high_df, 1, target_columns)

    assert len(result) == 1
    post_payload = mock_client.post.call_args.kwargs["json"]
    prompt = post_payload["prompt"].lower()

    assert "json" in prompt
    assert "weak" in prompt
    assert "vague" in prompt
    assert "single long string" in prompt
    assert "sub-section" in prompt
    assert "format" in post_payload and post_payload["format"] == "json"
    assert post_payload["options"]["num_predict"] == 3000


def test_data_synthesizer_end_to_end_with_mocked_ollama(
    sample_high_df: pd.DataFrame,
    tmp_path,
) -> None:
    """DataSynthesizer should output correct schema/row counts with mocked LLM rows."""
    target_columns = [f"target_{aspect}" for aspect in settings.EXPECTED_ASPECTS]

    input_csv = tmp_path / "labeled_cleaned.csv"
    output_csv = tmp_path / "labeled_cleaned_augmented.csv"
    sample_high_df.to_csv(input_csv, index=False)

    llm_rows = sample_high_df.iloc[[0, 1]].copy()
    llm_rows["rate_of_refund"] = [65.0, 88.0]
    for target_col in target_columns:
        llm_rows[target_col] = "medium"
    llm_rows["_synthetic"] = True

    mock_ollama = MagicMock()
    mock_ollama.generate_rows.return_value = llm_rows

    config = SynthesisConfig(
        input_csv=input_csv,
        output_csv=output_csv,
        num_degraded_rows=3,
        num_llm_rows=2,
        seed=3,
    )

    synthesizer = DataSynthesizer(config=config, ollama_generator=mock_ollama)
    result = synthesizer.synthesize()

    assert output_csv.exists()
    assert len(result) == len(sample_high_df) + 5
    assert list(result.columns) == [*list(sample_high_df.columns), "_synthetic"]

    synthetic_mask = result["_synthetic"].astype(bool)
    assert int(synthetic_mask.sum()) == 5

    synthetic_targets = result.loc[synthetic_mask, target_columns[0]].astype(str)
    assert set(synthetic_targets.unique()) <= {"low", "medium"}
