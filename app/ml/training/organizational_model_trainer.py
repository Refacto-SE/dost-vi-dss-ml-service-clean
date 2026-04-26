"""
Organizational model trainer.

Trains classifiers using numeric organizational features.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from app.ml.training.base_model_trainer import BaseModelTrainer
from app.ml.training.config import ModelConfig, OrganizationalConfig
from app.utils.model_input_adapter import adapt_features_for_model

logger = logging.getLogger(__name__)


class OrganizationalModelTrainer:
    """Trains and evaluates organizational classification model.

    Uses numeric organizational features to predict project outcome.
    Uses dependency injection for base trainer and configuration.
    """

    def __init__(
        self,
        base_trainer: Optional[BaseModelTrainer] = None,
        config: Optional[OrganizationalConfig] = None,
        model_config: Optional[ModelConfig] = None,
    ):
        """Initialize the organizational model trainer.

        Args:
            base_trainer: Base trainer instance (creates new if None)
            config: Organizational configuration (creates new if None)
            model_config: Model configuration for training settings
        """
        self.model_config = model_config or ModelConfig()
        self.config = config or OrganizationalConfig()

        self.base_trainer = base_trainer or BaseModelTrainer(
            config=self.model_config,
            use_grid_search=self.config.use_grid_search,
        )

        # Expose commonly used attributes from base trainer
        self.best_model = None
        self.best_model_name: Optional[str] = None
        self.best_score = 0.0
        self.evaluation_results: dict = {}

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> None:
        """Train all candidate classifiers and select the best one.

        Args:
            X_train: Training features (organizational numeric features)
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
        """
        self.base_trainer.train_all_models(
            X_train, y_train, X_test, y_test, model_type="organizational"
        )

        self._sync_from_base_trainer()

        logger.info(
            f"✓ Best model: {self.best_model_name} (F1-Weighted: {self.best_score:.4f})"
        )

    def _sync_from_base_trainer(self) -> None:
        """Synchronize state from base trainer to this trainer."""
        self.best_model = self.base_trainer.best_model
        self.best_model_name = self.base_trainer.best_model_name
        self.best_score = self.base_trainer.best_score
        self.evaluation_results = self.base_trainer.evaluation_results.copy()

    def save_model(self, output_dir: Path) -> None:
        """Save the best model and evaluation results.

        Args:
            output_dir: Directory to save model artifacts
        """
        model_config = {
            "model_type": "organizational",
            "use_grid_search": self.config.use_grid_search,
            "enable_feature_scaling": self.config.enable_feature_scaling,
            "handle_missing_values": self.config.handle_missing_values,
            "missing_value_strategy": self.config.missing_value_strategy,
        }

        feature_schema = {
            "input_type": "organizational_features",
            "feature_dimension": self.evaluation_results.get("feature_dimension"),
            "feature_names": self.config.feature_names,
        }

        self.base_trainer.save_model(
            output_dir=Path(output_dir),
            model_config=model_config,
            feature_schema=feature_schema,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions from the best model.

        Args:
            X: Input features (organizational features)

        Returns:
            Probability predictions for each class
        """
        model_input = (
            adapt_features_for_model(self.base_trainer.best_model, X)
            if self.base_trainer.best_model is not None
            else X
        )
        return self.base_trainer.predict_proba(model_input)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Get class predictions from the best model.

        Args:
            X: Input features (organizational features)

        Returns:
            Predicted class labels
        """
        model_input = (
            adapt_features_for_model(self.base_trainer.best_model, X)
            if self.base_trainer.best_model is not None
            else X
        )
        return self.base_trainer.predict(model_input)
