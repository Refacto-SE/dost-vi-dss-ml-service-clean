"""
Accuracy Service
Reads model accuracy metadata from trained metrics
"""

import json
from pathlib import Path

from fastapi import HTTPException, status

from app.core.config import settings


class AccuracyService:
    """Service for fetching lightweight model accuracy metadata."""

    def __init__(self) -> None:
        self.metrics_path = (
            settings.project_root
            / "trained_models"
            / "final_decision_model"
            / "metrics.json"
        )

    def get_accuracy(self) -> dict[str, float]:
        """Read best_f1_weighted from metrics.json and expose as accuracy."""
        if not self.metrics_path.exists():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Metrics file is missing: {self.metrics_path}",
            )

        metrics = self._load_metrics(self.metrics_path)

        try:
            value = float(metrics["best_f1_weighted"])
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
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
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Failed to parse metrics metadata",
            ) from exc


accuracy_service = AccuracyService()
