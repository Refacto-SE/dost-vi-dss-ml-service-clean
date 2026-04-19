"""Champion metric snapshot persistence and promotion decision helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CHAMPION_METRICS_FILENAME = "champion_metrics.json"


def read_champion_metrics(model_dir: Path) -> dict[str, Any] | None:
    """Read champion metric snapshot from disk.

    Args:
        model_dir: Directory containing model artifacts.

    Returns:
        Champion metrics dict if found and valid JSON, else None.
    """
    champion_path = Path(model_dir) / CHAMPION_METRICS_FILENAME
    if not champion_path.exists():
        return None

    with open(champion_path, "r", encoding="utf-8") as file:
        loaded = json.load(file)

    if not isinstance(loaded, dict):
        return None
    return loaded


def write_champion_metrics(model_dir: Path, metrics: dict[str, Any]) -> None:
    """Write champion metric snapshot to disk.

    Args:
        model_dir: Directory containing model artifacts.
        metrics: Metrics payload to persist.
    """
    output_dir = Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    champion_path = output_dir / CHAMPION_METRICS_FILENAME
    with open(champion_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def challenger_wins(
    challenger_f1: float,
    champion_metrics: dict[str, Any] | None,
    threshold: float,
    total_samples: int,
    min_samples: int,
) -> bool:
    """Determine if challenger should be promoted to champion.

    Rules:
      1) If sample size gate is not met, challenger never wins.
      2) If there is no existing champion snapshot, challenger wins.
      3) Otherwise challenger must satisfy:
         challenger_f1 > champion_f1 * threshold

    Args:
        challenger_f1: Challenger weighted F1 score.
        champion_metrics: Existing champion metrics snapshot.
        threshold: Multiplier applied to champion score.
        total_samples: Training dataset size used for this run.
        min_samples: Minimum required training rows.

    Returns:
        True when challenger should be promoted, otherwise False.
    """
    if total_samples < min_samples:
        return False

    if champion_metrics is None:
        return True

    champion_f1 = champion_metrics.get("best_f1_weighted")
    if champion_f1 is None:
        return True

    return float(challenger_f1) > float(champion_f1) * float(threshold)
