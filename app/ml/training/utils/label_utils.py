"""Label derivation and distribution helpers for the training pipeline."""

import logging
from collections import Counter
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def derive_label_from_aspect_targets(
    row: pd.Series,
    aspect_target_columns: dict[str, str],
    valid_aspect_labels: list[str],
    priority_labels: list[str],
) -> Optional[str]:
    """Derive a canonical label from available per-aspect target columns.

    Uses majority vote across all valid per-aspect labels.  Ties are broken
    by ``priority_labels`` order (first match wins).

    Args:
        row: A single DataFrame row.
        aspect_target_columns: Mapping of aspect name → target column name.
        valid_aspect_labels: Labels considered valid (e.g. ``["low", "medium", "high"]``).
        priority_labels: Ordered list used to break ties.

    Returns:
        The majority label string, or ``None`` if no valid aspect labels exist.
    """
    labels: list[str] = []

    for target_col in aspect_target_columns.values():
        if target_col not in row.index:
            continue

        value = row[target_col]
        if pd.isna(value):
            continue

        normalized = str(value).strip().lower()
        if normalized in valid_aspect_labels:
            labels.append(normalized)

    if not labels:
        return None

    counts = Counter(labels)
    max_count = max(counts.values())
    tie_candidates = {label for label, count in counts.items() if count == max_count}

    for label in priority_labels:
        if label in tie_candidates:
            return label

    return None


def log_class_distribution(
    labels: np.ndarray,
    label_classes: np.ndarray,
) -> None:
    """Log the distribution of target labels.

    Args:
        labels: Integer-encoded label array.
        label_classes: Array of class name strings (index corresponds to integer label).
    """
    logger.info("  Class distribution:")
    for idx, class_name in enumerate(label_classes):
        count = int(np.sum(labels == idx))
        percentage = count / len(labels) * 100
        logger.info(f"    {class_name}: {count} samples ({percentage:.1f}%)")
