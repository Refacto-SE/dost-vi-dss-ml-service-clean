"""
Accuracy Service
Reads model accuracy metadata from trained metrics and returns the
average F1-weighted score across all base models.
"""

import json
import logging
from pathlib import Path
from typing import Optional

from app.common.exceptions.http_exceptions import ServiceUnavailableException

from app.core.config import settings

logger = logging.getLogger(__name__)


class AccuracyService:
    """Service for fetching lightweight model accuracy metadata."""

    def __init__(self) -> None:
        self.models_dir = settings.trained_models_dir

    def get_accuracy(self) -> dict[str, float]:
        """Read best_f1_weighted from each base model's champion_metrics.json and
        return the arithmetic mean as the overall accuracy."""
        metrics_paths: list[Path] = []

        for aspect in settings.EXPECTED_ASPECTS:
            metrics_paths.append(
                self.models_dir / "aspect_models" / aspect / "champion_metrics.json"
            )

        metrics_paths.append(
            self.models_dir / "organizational_model" / "champion_metrics.json"
        )

        scores: list[float] = []
        for path in metrics_paths:
            score = self._read_f1(path)
            if score is not None:
                scores.append(score)

        if not scores:
            logger.error("No base model metrics files are available")
            raise ServiceUnavailableException(
                detail="Model metrics are temporarily unavailable",
            )

        average = sum(scores) / len(scores)
        logger.info(
            "Computed average accuracy across %d models: %.4f", len(scores), average
        )
        return {"accuracy": round(average, 6)}

    def _read_f1(self, metrics_path: Path) -> Optional[float]:
        """Load best_f1_weighted from a single champion_metrics.json.

        Returns None (and logs a warning) if the file is missing or malformed
        rather than raising, so one missing model doesn't break the whole call.
        """
        if not metrics_path.exists():
            logger.warning("Metrics file not found: %s", metrics_path)
            return None

        metrics = self._load_metrics(metrics_path)

        try:
            return float(metrics["best_f1_weighted"])
        except (KeyError, TypeError, ValueError):
            logger.warning("best_f1_weighted missing or invalid in %s", metrics_path)
            return None

    @staticmethod
    def _load_metrics(metrics_path: Path) -> dict:
        """Load metrics JSON payload from disk."""
        try:
            with metrics_path.open("r", encoding="utf-8") as file:
                return json.load(file)
        except json.JSONDecodeError as exc:
            logger.error("Failed to parse metrics metadata at %s", metrics_path)
            raise ServiceUnavailableException(
                detail="Failed to parse metrics metadata",
            ) from exc


accuracy_service = AccuracyService()
