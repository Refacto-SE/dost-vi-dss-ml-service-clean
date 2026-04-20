"""
Accuracy Service
Reads model accuracy metadata from trained metrics
"""

import json
import logging
from pathlib import Path

from app.common.exceptions.http_exceptions import ServiceUnavailableException

from app.core.config import settings

logger = logging.getLogger(__name__)


class AccuracyService:
    """Service for fetching lightweight model accuracy metadata."""

    def __init__(self) -> None:
        self.metrics_path = (
            settings.trained_models_dir / "final_decision_model" / "metrics.json"
        )

    def get_accuracy(self) -> dict[str, float]:
        """Read best_f1_weighted from metrics.json and expose as accuracy."""
        if not self.metrics_path.exists():
            logger.error("Metrics file is missing")
            raise ServiceUnavailableException(
                detail="Model metrics are temporarily unavailable",
            )

        metrics = self._load_metrics(self.metrics_path)

        try:
            value = float(metrics["best_f1_weighted"])
        except (KeyError, TypeError, ValueError) as exc:
            logger.error(
                "best_f1_weighted is missing or invalid in metrics metadata at %s",
                self.metrics_path,
                exc_info=True,
            )
            raise ServiceUnavailableException(
                detail="best_f1_weighted is unavailable in metrics metadata",
            ) from exc

        return {"accuracy": value}

    @staticmethod
    def _load_metrics(metrics_path: Path) -> dict:
        """Load metrics JSON payload from disk."""
        try:
            with metrics_path.open("r", encoding="utf-8") as file:
                return json.load(file)
        except json.JSONDecodeError as exc:
            logger.error("Failed to parse metrics metadata")
            raise ServiceUnavailableException(
                detail="Failed to parse metrics metadata",
            ) from exc


accuracy_service = AccuracyService()
