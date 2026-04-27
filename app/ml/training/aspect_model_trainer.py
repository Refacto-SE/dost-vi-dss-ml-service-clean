"""
Aspect-specific model trainer.

Trains individual classifiers for each aspect using BERT embeddings.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from app.ml.training.base_model_trainer import BaseModelTrainer
from app.ml.training.config import AspectConfig, ModelConfig
from app.utils.model_input_adapter import adapt_features_for_model

logger = logging.getLogger(__name__)


class AspectModelTrainer:
    """Trains and evaluates aspect-specific classification models.

    Each aspect model is trained independently using its BERT embeddings.
    Uses dependency injection for base trainer and configuration.
    """

    def __init__(
        self,
        aspect_name: str,
        base_trainer: Optional[BaseModelTrainer] = None,
        config: Optional[AspectConfig] = None,
        model_config: Optional[ModelConfig] = None,
    ):
        """Initialize the aspect model trainer.

        Args:
            aspect_name: Name of the aspect (e.g., 'marketing', 'technological')
            base_trainer: Base trainer instance (creates new if None)
            config: Aspect configuration (creates new if None)
            model_config: Model configuration for training settings
        """
        self.aspect_name = aspect_name
        self.model_config = model_config or ModelConfig()
        self.config = config or AspectConfig(aspect_name=aspect_name)

        self.base_trainer = base_trainer or BaseModelTrainer(config=self.model_config)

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
            X_train: Training features (BERT embeddings)
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
        """
        self.config.embedding_dimension = X_train.shape[1]

        self.base_trainer.train_all_models(
            X_train, y_train, X_test, y_test, model_type=f"{self.aspect_name}_aspect"
        )

        self._sync_from_base_trainer()
        self.evaluation_results["aspect"] = self.aspect_name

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
            "aspect": self.aspect_name,
            "model_type": "aspect_classifier",
        }

        feature_schema = {
            "input_type": "bert_embeddings",
            "aspect": self.aspect_name,
            "embedding_dimension": self.config.embedding_dimension
            or self.evaluation_results.get("feature_dimension"),
        }

        self.base_trainer.save_model(
            output_dir=Path(output_dir),
            model_config=model_config,
            feature_schema=feature_schema,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions from the best model.

        Args:
            X: Input features (BERT embeddings)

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
            X: Input features (BERT embeddings)

        Returns:
            Predicted class labels
        """
        model_input = (
            adapt_features_for_model(self.base_trainer.best_model, X)
            if self.base_trainer.best_model is not None
            else X
        )
        return self.base_trainer.predict(model_input)
