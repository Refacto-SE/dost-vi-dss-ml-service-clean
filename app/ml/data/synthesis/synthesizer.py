"""Orchestrator for synthetic data augmentation."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from app.core.config import settings

from .config import SynthesisConfig
from .degrader import TextDegrader
from .ollama_generator import OllamaGenerator
from .template_generator import TemplateGenerator

logger = logging.getLogger(__name__)


class DataSynthesizer:
    """Load labeled data, generate synthetic low/medium rows, and save output."""

    def __init__(
        self,
        config: SynthesisConfig | None = None,
        degrader: TextDegrader | None = None,
        ollama_generator: OllamaGenerator | None = None,
        template_generator: TemplateGenerator | None = None,
    ):
        self.config = config or SynthesisConfig()
        self.degrader = degrader or TextDegrader(seed=self.config.seed)
        self.ollama_generator = ollama_generator or OllamaGenerator(
            config=self.config,
            seed=self.config.seed + 1,
        )
        self.template_generator = template_generator or TemplateGenerator(
            config=self.config,
            seed=self.config.seed + 2,
        )

    def synthesize(
        self,
        num_degraded_rows: int | None = None,
        num_llm_rows: int | None = None,
        num_template_rows: int | None = None,
        skip_llm: bool = False,
        skip_template: bool = False,
        output_csv: Path | None = None,
    ) -> pd.DataFrame:
        """Run synthesis pipeline and return augmented DataFrame."""
        input_path = self.config.input_csv
        output_path = Path(output_csv) if output_csv else self.config.output_csv

        if not input_path.exists():
            raise FileNotFoundError(f"Input CSV not found: {input_path}")

        logger.info(f"Loading labeled data from {input_path}")
        source_df = pd.read_csv(input_path)
        if source_df.empty:
            raise ValueError("Input dataset is empty; nothing to synthesize")

        target_columns = [
            f"target_{aspect}"
            for aspect in settings.EXPECTED_ASPECTS
            if f"target_{aspect}" in source_df.columns
        ]
        if not target_columns:
            raise ValueError("No target_* columns found in input data")

        seed_pool = self._select_seed_pool(source_df, target_columns)

        degraded_count = (
            self.config.num_degraded_rows
            if num_degraded_rows is None
            else num_degraded_rows
        )
        llm_count = self.config.num_llm_rows if num_llm_rows is None else num_llm_rows
        template_count = (
            self.config.num_template_rows
            if num_template_rows is None
            else num_template_rows
        )

        degraded_df = self.degrader.generate(
            seed_pool=seed_pool,
            num_rows=degraded_count,
            target_columns=target_columns,
        )

        llm_df = pd.DataFrame(columns=[*source_df.columns, "_synthetic"])
        if not skip_llm and llm_count > 0:
            llm_df = self.ollama_generator.generate_rows(
                seed_pool=seed_pool,
                num_rows=llm_count,
                target_columns=target_columns,
            )

        template_df = pd.DataFrame(columns=[*source_df.columns, "_synthetic"])
        if not skip_template and template_count > 0:
            template_df = self.template_generator.generate_rows(
                seed_pool=seed_pool,
                num_rows=template_count,
                target_columns=target_columns,
            )

        synthetic_parts = [
            df for df in [degraded_df, llm_df, template_df] if not df.empty
        ]
        if synthetic_parts:
            synthetic_df = pd.concat(synthetic_parts, ignore_index=True, sort=False)
        else:
            synthetic_df = pd.DataFrame(columns=[*source_df.columns, "_synthetic"])

        real_df = source_df.copy()
        if "_synthetic" not in real_df.columns:
            real_df["_synthetic"] = False
        else:
            real_df["_synthetic"] = real_df["_synthetic"].fillna(False).astype(bool)

        if not synthetic_df.empty:
            synthetic_df["_synthetic"] = True

        combined_df = pd.concat([real_df, synthetic_df], ignore_index=True, sort=False)

        ordered_columns = [*source_df.columns]
        if "_synthetic" not in ordered_columns:
            ordered_columns.append("_synthetic")
        combined_df = combined_df[ordered_columns]

        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined_df.to_csv(output_path, index=False)

        self._log_summary(
            before_df=source_df,
            after_df=combined_df,
            target_columns=target_columns,
            degraded_count=len(degraded_df),
            llm_count=len(llm_df),
            template_count=len(template_df),
            output_path=output_path,
        )

        return combined_df

    def _select_seed_pool(
        self, source_df: pd.DataFrame, target_columns: list[str]
    ) -> pd.DataFrame:
        """Select high-viability rows to use as style/content seeds."""
        normalized_targets = (
            source_df[target_columns]
            .astype("string")
            .apply(lambda col: col.str.strip().str.lower())
        )

        strict_high = source_df.loc[(normalized_targets == "high").all(axis=1)]
        if not strict_high.empty:
            logger.info(
                f"Using {len(strict_high)} strict high rows as synthesis seed pool"
            )
            return strict_high

        relaxed_high = source_df.loc[(normalized_targets == "high").any(axis=1)]
        if not relaxed_high.empty:
            logger.warning(
                f"No strict all-high rows found; falling back to {len(relaxed_high)} rows with at least one high target"
            )
            return relaxed_high

        raise ValueError("No high-viability rows available for synthetic seed pool")

    def _log_summary(
        self,
        before_df: pd.DataFrame,
        after_df: pd.DataFrame,
        target_columns: list[str],
        degraded_count: int,
        llm_count: int,
        template_count: int,
        output_path: Path,
    ) -> None:
        """Log before/after class counts and synthetic breakdown."""
        before_counts = self._class_counts(before_df, target_columns)
        after_counts = self._class_counts(after_df, target_columns)

        logger.info(f"Data synthesis output saved to {output_path}")
        logger.info(f"Rows before: {len(before_df)} | after: {len(after_df)}")
        logger.info(
            f"Synthetic rows added: total={degraded_count + llm_count + template_count} "
            f"(rule-based={degraded_count}, llm={llm_count}, template={template_count})"
        )
        logger.info(
            f"Class distribution before: low={before_counts.get('low', 0)} medium={before_counts.get('medium', 0)} high={before_counts.get('high', 0)}"
        )
        logger.info(
            f"Class distribution after: low={after_counts.get('low', 0)} medium={after_counts.get('medium', 0)} high={after_counts.get('high', 0)}"
        )

    @staticmethod
    def _class_counts(df: pd.DataFrame, target_columns: list[str]) -> dict[str, int]:
        """Return normalized class counts using the first available target column."""
        if not target_columns:
            return {}

        label_col = target_columns[0]
        if label_col not in df.columns:
            return {}

        normalized = df[label_col].astype("string").str.strip().str.lower()
        counts = normalized.value_counts(dropna=True)
        return {
            "low": int(counts.get("low", 0)),
            "medium": int(counts.get("medium", 0)),
            "high": int(counts.get("high", 0)),
        }
