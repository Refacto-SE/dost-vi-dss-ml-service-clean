"""Champion artifact backup/restore helpers for training deployment gate."""

from __future__ import annotations

import shutil
from pathlib import Path

from app.ml.training.champion_store import CHAMPION_METRICS_FILENAME

MODEL_FILENAME = "model.pkl"
BACKUP_SUFFIX = ".champion_backup"
ROLLBACK_ARTIFACTS: tuple[str, ...] = (
    MODEL_FILENAME,
    "metrics.json",
    "config.json",
    "feature_schema.json",
    CHAMPION_METRICS_FILENAME,
)


def extract_best_f1_from_metrics(metrics: dict | None) -> float | None:
    """Return best weighted F1 score from metrics payload when present."""
    if not metrics:
        return None

    score = metrics.get("best_f1_weighted")
    if score is None:
        return None

    return float(score)


def backup_champion_artifacts(output_dir: Path) -> None:
    """Snapshot champion artifacts for rollback before challenger training."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for artifact_name in ROLLBACK_ARTIFACTS:
        artifact_path = output_dir / artifact_name
        backup_path = output_dir / f"{artifact_name}{BACKUP_SUFFIX}"

        if backup_path.exists():
            backup_path.unlink()

        if artifact_path.exists():
            shutil.copy2(artifact_path, backup_path)


def restore_champion_artifacts(output_dir: Path) -> None:
    """Restore champion artifacts, removing challenger artifacts when no backup exists."""
    for artifact_name in ROLLBACK_ARTIFACTS:
        artifact_path = output_dir / artifact_name
        backup_path = output_dir / f"{artifact_name}{BACKUP_SUFFIX}"

        if backup_path.exists():
            shutil.copy2(backup_path, artifact_path)
        elif artifact_path.exists():
            # No prior champion artifact existed; remove unpromoted challenger artifact.
            artifact_path.unlink()


def cleanup_champion_backups(output_dir: Path) -> None:
    """Delete temporary champion backup artifacts after promotion decision."""
    for artifact_name in ROLLBACK_ARTIFACTS:
        backup_path = output_dir / f"{artifact_name}{BACKUP_SUFFIX}"
        if backup_path.exists():
            backup_path.unlink()
