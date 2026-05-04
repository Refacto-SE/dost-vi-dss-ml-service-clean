"""Ollama-powered generator for weak/empty synthetic proposal rows."""

from __future__ import annotations

import json
import logging
import random
import re
from typing import Sequence

import httpx
import pandas as pd

from app.core.config import settings

from .config import SynthesisConfig
from .diversity_context import sample_context
from .ollama_prompt import build_proposal_prompt

logger = logging.getLogger(__name__)


class OllamaGenerator:
    """Generate synthetic weak rows using a local Ollama model."""

    def __init__(self, config: SynthesisConfig, seed: int | None = None):
        self.config = config
        self.rng = random.Random(config.seed if seed is None else seed)
        self.aspect_columns = [
            f"{aspect}_aspect" for aspect in settings.EXPECTED_ASPECTS
        ]

    def generate_rows(
        self,
        seed_pool: pd.DataFrame,
        num_rows: int,
        target_columns: Sequence[str],
    ) -> pd.DataFrame:
        """Generate synthetic rows using Ollama with seed style references."""
        if num_rows <= 0:
            return pd.DataFrame(columns=[*seed_pool.columns, "_synthetic"])

        if seed_pool.empty:
            return pd.DataFrame(columns=[*seed_pool.columns, "_synthetic"])

        if not self._is_available():
            logger.warning("Skipping LLM synthesis rows — Ollama is unavailable")
            return pd.DataFrame(columns=[*seed_pool.columns, "_synthetic"])

        rows: list[dict] = []
        seen_rows: list[dict] = []
        attempts = 0
        max_attempts = num_rows * self.config.max_retry_multiplier

        # Group by sector and organization type for stratified sampling
        buckets = [
            group for _, group in seed_pool.groupby(["sector", "organization_type"])
        ]
        if not buckets:
            buckets = [seed_pool]

        while len(rows) < num_rows and attempts < max_attempts:
            attempts += 1
            bucket = self.rng.choice(buckets)
            reference_row = bucket.iloc[self.rng.randrange(len(bucket))]

            sector = str(reference_row.get("sector", ""))
            ctx = sample_context(sector, self.rng)
            prompt = self._build_prompt(reference_row, ctx)

            payload = {
                "model": self.config.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.85,
                    "num_predict": 3000,
                },
            }

            try:
                with httpx.Client(timeout=self.config.ollama_timeout) as client:
                    response = client.post(
                        f"{self.config.ollama_base_url.rstrip('/')}/api/generate",
                        json=payload,
                    )
                    response.raise_for_status()

                response_text = str(response.json().get("response", "")).strip()
                generated = self._parse_json(response_text)
                if generated is None:
                    logger.warning("Skipping one LLM row due to invalid JSON response")
                    continue

                row = self._build_row_from_generated(
                    generated=generated,
                    reference_row=reference_row,
                    target_columns=target_columns,
                )

                if self._is_near_duplicate(row, seen_rows, self.config.dedup_threshold):
                    logger.warning(
                        "Skipping generated row due to >%d%% token overlap",
                        int(self.config.dedup_threshold * 100),
                    )
                    continue

                seen_rows.append(row)
                rows.append(row)
            except Exception as exc:
                logger.warning(f"Ollama row generation failed: {exc}")

        if attempts >= max_attempts and len(rows) < num_rows:
            logger.warning(
                f"Stopped LLM generation after {max_attempts} attempts. Yielded {len(rows)}/{num_rows} unique rows."
            )

        return pd.DataFrame(rows)

    def _build_prompt(self, reference_row: pd.Series, context: dict) -> str:
        """Build structured prompt for weak proposal generation."""
        return build_proposal_prompt(reference_row, context=context)

    def _build_row_from_generated(
        self,
        generated: dict,
        reference_row: pd.Series,
        target_columns: Sequence[str],
    ) -> dict:
        row = reference_row.copy().to_dict()

        allowed_columns = {
            "status_of_refund",
            "profit_status",
            "organization_type",
            "enterprise_type",
            "sector",
            "years_operated",
            "total_workers",
            "ifund",
            "total_project_cost",
            "proponent_equity",
            *self.aspect_columns,
        }

        for key, value in generated.items():
            if key in allowed_columns:
                row[key] = value

        # Enforce weak organizational indicators even if model drifts.
        row["ifund"] = 0.0
        row["total_project_cost"] = 0.0
        row["proponent_equity"] = 0.0
        row["years_operated"] = float(
            self._coerce_int(row.get("years_operated"), 1, 0, 3)
        )
        row["total_workers"] = float(
            self._coerce_int(row.get("total_workers"), 2, 1, 5)
        )

        for col in self.aspect_columns:
            text = self._to_text(row.get(col))
            row[col] = text if text else "not available"

        label = self.rng.choice(["low", "medium"])
        if label == "low":
            row["rate_of_refund"] = self.rng.uniform(0.0, 59.9999)
        else:
            row["rate_of_refund"] = self.rng.uniform(60.0, 94.9999)

        for col in target_columns:
            row[col] = label
        row["_synthetic"] = True

        return row

    def _is_near_duplicate(
        self, candidate: dict, seen: list[dict], threshold: float
    ) -> bool:
        """Check if candidate row shares >threshold token overlap with any seen row."""
        if not seen:
            return False

        def extract_tokens(row_dict: dict) -> set[str]:
            text = " ".join(str(row_dict.get(col, "")) for col in self.aspect_columns)
            return set(text.lower().split())

        candidate_tokens = extract_tokens(candidate)
        if not candidate_tokens:
            return False

        for seen_row in seen:
            seen_tokens = extract_tokens(seen_row)
            if not seen_tokens:
                continue

            intersection = len(candidate_tokens & seen_tokens)
            union = len(candidate_tokens | seen_tokens)
            if union == 0:
                continue

            jaccard = intersection / union
            if jaccard > threshold:
                return True

        return False

    def _is_available(self) -> bool:
        """Check if local Ollama is reachable."""
        try:
            timeout = min(5.0, float(self.config.ollama_timeout))
            with httpx.Client(timeout=timeout) as client:
                response = client.get(
                    f"{self.config.ollama_base_url.rstrip('/')}/api/tags"
                )
                return response.status_code == 200
        except Exception:
            return False

    @staticmethod
    def _parse_json(response_text: str) -> dict | None:
        """Parse JSON object from raw model output."""
        if not response_text:
            return None

        trimmed = response_text.strip()
        if trimmed.startswith("```"):
            trimmed = re.sub(r"^```[a-zA-Z]*\n|```$", "", trimmed).strip()

        try:
            parsed = json.loads(trimmed)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", response_text, re.DOTALL)
        if not match:
            return None

        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _coerce_int(value: object, default: int, minimum: int, maximum: int) -> int:
        try:
            coerced = int(float(str(value).strip()))
        except Exception:
            coerced = default
        return max(minimum, min(maximum, coerced))

    @staticmethod
    def _to_text(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, float) and pd.isna(value):
            return ""
        return str(value).strip()
