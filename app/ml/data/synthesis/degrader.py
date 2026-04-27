"""Rule-based text and feature degrader for synthetic training rows."""

from __future__ import annotations

import random
from typing import Sequence

import pandas as pd

from app.core.config import settings


class TextDegrader:
    """Generate degraded proposal rows from high-viability seed rows."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.aspect_columns = [
            f"{aspect}_aspect" for aspect in settings.EXPECTED_ASPECTS
        ]
        self._financial_zero_cols = [
            "ifund",
            "total_project_cost",
            "proponent_equity",
        ]

    def generate(
        self,
        seed_pool: pd.DataFrame,
        num_rows: int,
        target_columns: Sequence[str],
    ) -> pd.DataFrame:
        """Generate degraded rows from a seed pool."""
        if num_rows <= 0:
            return pd.DataFrame(columns=[*seed_pool.columns, "_synthetic"])

        if seed_pool.empty:
            raise ValueError("Cannot generate degraded rows from an empty seed pool")

        degraded_rows: list[dict] = []
        for _ in range(num_rows):
            source_row = seed_pool.iloc[self.rng.randrange(len(seed_pool))]
            degraded_rows.append(
                self._degrade_single_row(
                    source_row=source_row, target_columns=target_columns
                )
            )

        return pd.DataFrame(degraded_rows)

    def _degrade_single_row(
        self, source_row: pd.Series, target_columns: Sequence[str]
    ) -> dict:
        row = source_row.copy().to_dict()

        self._truncate_aspect_text(row)
        self._empty_random_aspects(row)
        self._inject_typos(row)
        self._cut_incomplete_sentences(row)
        self._weaken_organizational_features(row)

        label, rate = self._sample_low_or_medium_target()
        row["rate_of_refund"] = rate
        for col in target_columns:
            row[col] = label
        row["_synthetic"] = True

        return row

    def _truncate_aspect_text(self, row: dict) -> None:
        """Keep only 5-20% of each aspect text."""
        for col in self.aspect_columns:
            if col not in row:
                continue

            text = self._to_text(row[col])
            if not text:
                continue

            keep_ratio = self.rng.uniform(0.05, 0.20)
            keep_length = max(12, int(len(text) * keep_ratio))
            row[col] = text[:keep_length].strip() or "not available"

    def _empty_random_aspects(self, row: dict) -> None:
        """Replace 2-4 random aspect columns with placeholder text."""
        available_cols = [col for col in self.aspect_columns if col in row]
        if not available_cols:
            return

        num_to_empty = self.rng.randint(2, min(4, len(available_cols)))
        for col in self.rng.sample(available_cols, k=num_to_empty):
            row[col] = "not available"

    def _inject_typos(self, row: dict) -> None:
        """Inject random swap/delete/duplicate character typos (5-15%)."""
        for col in self.aspect_columns:
            if col not in row:
                continue

            text = self._to_text(row[col])
            if not text or text.lower() == "not available":
                continue

            typo_ratio = self.rng.uniform(0.05, 0.15)
            row[col] = self._inject_char_typos(text, typo_ratio)

    def _cut_incomplete_sentences(self, row: dict) -> None:
        """Cut texts mid-sentence to simulate incomplete sections."""
        for col in self.aspect_columns:
            if col not in row:
                continue

            text = self._to_text(row[col])
            if len(text) < 20 or text.lower() == "not available":
                continue

            if self.rng.random() > 0.6:
                continue

            cut_start = max(8, int(len(text) * 0.35))
            cut_end = max(cut_start + 1, int(len(text) * 0.80))
            cut_idx = self.rng.randint(cut_start, cut_end)
            row[col] = text[:cut_idx].strip()

    def _weaken_organizational_features(self, row: dict) -> None:
        """Reduce organizational strength indicators to weak values."""
        for col in self._financial_zero_cols:
            if col in row:
                row[col] = 0.0

        if "years_operated" in row:
            row["years_operated"] = float(self.rng.randint(0, 2))
        if "total_workers" in row:
            row["total_workers"] = float(self.rng.randint(1, 3))

    def _sample_low_or_medium_target(self) -> tuple[str, float]:
        label = self.rng.choice(["low", "medium"])
        if label == "low":
            return label, self.rng.uniform(0.0, 59.9999)
        return label, self.rng.uniform(60.0, 94.9999)

    def _inject_char_typos(self, text: str, ratio: float) -> str:
        chars = list(text)
        if not chars:
            return text

        operations = max(1, int(len(chars) * ratio))
        for _ in range(operations):
            if len(chars) <= 1:
                break

            op = self.rng.choice(["swap", "delete", "duplicate"])
            if op == "swap" and len(chars) > 2:
                idx = self.rng.randint(0, len(chars) - 2)
                chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
            elif op == "delete" and len(chars) > 1:
                idx = self.rng.randint(0, len(chars) - 1)
                chars.pop(idx)
            else:
                idx = self.rng.randint(0, len(chars) - 1)
                chars.insert(idx, chars[idx])

        return "".join(chars)

    @staticmethod
    def _to_text(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, float) and pd.isna(value):
            return ""
        return str(value).strip()
