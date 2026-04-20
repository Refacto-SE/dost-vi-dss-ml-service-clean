"""Service for merging extracted refund labels with the clean dataset."""

import logging
from pathlib import Path

import pandas as pd

from app.core.config import settings
from app.ml.training.config.target_config import TargetConfig

from .config import LabelingConfig
from .utils import best_fuzzy_match, normalize_identifier

logger = logging.getLogger(__name__)


class LabelMerger:
    """Service to merge labeled data into a cleaned dataset and perform fuzzy matching."""

    def __init__(self, config: LabelingConfig):
        self.config = config

    def merge_and_save(
        self,
        clean_df: pd.DataFrame,
        output_path: Path | None = None,
    ) -> None:
        """Merge the extracted labels into the existing cleaned data CSV and save."""
        if clean_df is None or clean_df.empty:
            logger.warning("No clean data provided. Aborting merge.")
            return

        if self.config.output_dir is None:
            raise ValueError("output_dir must be specified in the configuration")

        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        if output_path is None:
            output_path = self.config.output_dir / "labeled.csv"

        cleaned_csv_path = self.config.output_dir / self.config.data_filename
        if not cleaned_csv_path.exists():
            logger.error(f"Intermediate clean dataset not found: {cleaned_csv_path}")
            return

        logger.info(f"Merging extracted labels into {cleaned_csv_path.name}")
        output_df = pd.read_csv(cleaned_csv_path)

        for col in [self.config.target_rate_col, self.config.target_status_col]:
            if col in output_df.columns:
                output_df = output_df.drop(columns=[col])

        # Prepare base empty output columns
        output_df[self.config.target_rate_col] = None
        output_df[self.config.target_status_col] = None

        # Normalize ALL potential columns in output_df that might be used
        valid_dest_cols = set(self.config.identifier_mapping.values())
        for dest_col in valid_dest_cols:
            if dest_col in output_df.columns:
                output_df[f"_merge_norm_{dest_col}"] = output_df[dest_col].map(
                    normalize_identifier
                )
            else:
                logger.warning(
                    f"Target dataset does not have expected column '{dest_col}' mapping"
                )

        label_df = clean_df[
            [
                self.config.target_identifier_col,
                self.config.target_rate_col,
                self.config.target_status_col,
                self.config.target_join_hint_col,
            ]
        ].copy()

        label_df["_merge_key"] = label_df[self.config.target_identifier_col].map(
            normalize_identifier
        )
        label_df = label_df.drop(columns=[self.config.target_identifier_col])
        # Keep last item among the same hint and merge_key combination
        label_df = label_df.drop_duplicates(
            subset=["_merge_key", self.config.target_join_hint_col], keep="last"
        )

        # Build per-group lookup tables: join_target -> (norm_col, keys, lookup)
        group_index: dict[str, tuple[str, list[str], dict]] = {}
        for join_target, group_labels in label_df.groupby(
            self.config.target_join_hint_col
        ):
            norm_col = f"_merge_norm_{join_target}"
            group_keys = group_labels["_merge_key"].tolist()
            group_lookup = group_labels.set_index("_merge_key").to_dict("index")
            group_index[str(join_target)] = (norm_col, group_keys, group_lookup)

        # Row-by-row matching: each row independently searches every group
        # to find the best match across all available identifier columns.
        matched_count = 0
        for idx in output_df.index:
            best_match_labels = None
            best_ratio = 0.0

            for join_target, (
                norm_col,
                group_keys,
                group_lookup,
            ) in group_index.items():
                if norm_col not in output_df.columns:
                    continue
                key = output_df.at[idx, norm_col]
                if pd.isna(key) or not key:
                    continue
                result = best_fuzzy_match(str(key), group_keys, min_ratio=0.65)
                if result is not None:
                    match, ratio = result
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_match_labels = group_lookup.get(match)

            if best_match_labels:
                rate_val = best_match_labels.get(self.config.target_rate_col)
                status_val = best_match_labels.get(self.config.target_status_col)

                # Assign each field independently so a missing rate doesn't
                # prevent the status from being written, and vice versa.
                if rate_val is not None:
                    output_df.at[idx, self.config.target_rate_col] = rate_val
                if status_val is not None:
                    output_df.at[idx, self.config.target_status_col] = status_val

                matched_count += 1

        if matched_count:
            logger.info(
                f"Filled {matched_count} rows using row-by-row fuzzy matching "
                f"across identifier columns: {list(group_index.keys())}"
            )

        # Derive per-aspect target labels from rate_of_refund.
        # Rows with missing rate_of_refund keep missing targets (NaN/None).
        self._populate_aspect_targets(output_df)

        # Drop temporary normalized merge columns
        for dest_col in valid_dest_cols:
            merge_norm_col = f"_merge_norm_{dest_col}"
            if merge_norm_col in output_df.columns:
                output_df = output_df.drop(columns=[merge_norm_col])

        target_cols = [self.config.target_rate_col, self.config.target_status_col]
        ordered_target_cols = [col for col in target_cols if col in output_df.columns]
        remaining_cols = [
            col for col in output_df.columns if col not in ordered_target_cols
        ]
        output_df = output_df[ordered_target_cols + remaining_cols]

        output_df.to_csv(output_path, index=False)
        logger.info(f"Labeled dataset saved to {output_path}")

    @staticmethod
    def _populate_aspect_targets(output_df: pd.DataFrame) -> None:
        """Generate target_* columns from rate_of_refund using configured thresholds."""
        target_config = TargetConfig()
        target_cols = [f"target_{aspect}" for aspect in settings.EXPECTED_ASPECTS]

        def classify_or_none(value: float | int | str | None) -> str | None:
            if value is None:
                return None
            if isinstance(value, float) and pd.isna(value):
                return None
            return target_config.classify_rate_of_refund(float(value))

        base_targets = output_df["rate_of_refund"].map(classify_or_none)
        for target_col in target_cols:
            output_df[target_col] = base_targets
