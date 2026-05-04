"""Generator for deterministic, hardcoded synthetic proposal rows based on SETUP Form 001."""

from __future__ import annotations

import logging
import random
from typing import Sequence

import pandas as pd

from app.core.config import settings
from app.ml.data.extraction.extractors import AspectExtractor

from .config import SynthesisConfig
from .templates import ASPECT_TEMPLATES

logger = logging.getLogger(__name__)


class TemplateGenerator:
    """Generate synthetic weak rows deterministically using hardcoded templates."""

    def __init__(self, config: SynthesisConfig, seed: int | None = None):
        self.config = config
        self.rng = random.Random(config.seed if seed is None else seed)
        self.aspect_columns = [
            f"{aspect}_aspect" for aspect in settings.EXPECTED_ASPECTS
        ]
        self.cleaner = AspectExtractor()

    def generate_rows(
        self,
        seed_pool: pd.DataFrame,
        num_rows: int,
        target_columns: Sequence[str],
    ) -> pd.DataFrame:
        """Generate synthetic rows using fixed templates with seed style references."""
        if num_rows <= 0:
            return pd.DataFrame(columns=[*seed_pool.columns, "_synthetic"])

        if seed_pool.empty:
            return pd.DataFrame(columns=[*seed_pool.columns, "_synthetic"])

        rows: list[dict] = []

        # Group by sector and organization type for stratified sampling
        buckets = [
            group for _, group in seed_pool.groupby(["sector", "organization_type"])
        ]
        if not buckets:
            buckets = [seed_pool]

        for _ in range(num_rows):
            bucket = self.rng.choice(buckets)
            reference_row = bucket.iloc[self.rng.randrange(len(bucket))]

            row = self._build_row(
                reference_row=reference_row,
                target_columns=target_columns,
            )
            rows.append(row)

        return pd.DataFrame(rows)

    def _build_row(
        self,
        reference_row: pd.Series,
        target_columns: Sequence[str],
    ) -> dict:
        row = reference_row.copy().to_dict()
        sector = str(row.get("sector", "unknown sector"))

        # Map aspect names to our template keys
        # The expected aspect names in settings.EXPECTED_ASPECTS are usually:
        # ["marketing", "technological", "management", "socio_economic", "environmental", "financial"]

        for aspect_col in self.aspect_columns:
            # "marketing_aspect" -> "marketing"
            base_aspect = aspect_col.replace("_aspect", "")

            # Fetch a random raw template
            templates = ASPECT_TEMPLATES.get(base_aspect)
            if templates:
                raw_text = self.rng.choice(templates)
                # Substitute the sector placeholder
                substituted_text = raw_text.format(sector=sector)
                # Clean it using the same pipeline as the real extractor
                cleaned_text = self.cleaner._clean_text(substituted_text)
            else:
                cleaned_text = "not available"

            row[aspect_col] = cleaned_text

        # Enforce weak organizational indicators (same as OllamaGenerator)
        row["ifund"] = 0.0
        row["total_project_cost"] = 0.0
        row["proponent_equity"] = 0.0
        row["years_operated"] = float(
            self._coerce_int(row.get("years_operated"), 1, 0, 3)
        )
        row["total_workers"] = float(
            self._coerce_int(row.get("total_workers"), 2, 1, 5)
        )

        # Labels and rate of refund
        label = self.rng.choice(["low"])
        if label == "low":
            row["rate_of_refund"] = self.rng.uniform(0.0, 59.9999)
        else:
            row["rate_of_refund"] = self.rng.uniform(60.0, 94.9999)

        for col in target_columns:
            row[col] = label

        row["_synthetic"] = True

        return row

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
