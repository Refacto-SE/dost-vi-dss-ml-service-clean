"""
Base model trainer - contains common training logic.
Extracts shared functionality to avoid code duplication across trainers.
Supports both simple training and grid search hyperparameter tuning.
"""

import json
import logging
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from app.ml.training.config import GridSearchConfig, ModelConfig
from app.utils.model_input_adapter import adapt_features_for_model

logger = logging.getLogger(__name__)


class BaseModelTrainer:
    """
    Base trainer containing common training, evaluation, and persistence logic.

    This class handles:
    - Model initialization with standard classifiers
    - Single model training and evaluation (with optional grid search)
    - Metrics calculation (accuracy, F1, ROC-AUC)
    - Model persistence (saving/loading)
    - Best model selection
    """

    def __init__(
        self,
        config: Optional[ModelConfig] = None,
        grid_search_config: Optional[GridSearchConfig] = None,
        use_grid_search: bool = False,
    ):
        """
        Initialize base model trainer.

        Args:
            config: Model configuration (uses defaults if None)
            grid_search_config: Grid search configuration (uses defaults if None)
            use_grid_search: Whether to use grid search for hyperparameter tuning
        """
        self.config = config or ModelConfig()
        self.grid_search_config = grid_search_config or GridSearchConfig()
        self.use_grid_search = use_grid_search

        # Initialize standard classifiers
        self.classifiers = self._initialize_classifiers()

        # Tracking best model
        self.best_model: Optional[Any] = None
        self.best_model_name: Optional[str] = None
        self.best_score = 0.0
        self.best_params: Optional[Dict[str, Any]] = None
        self.evaluation_results: Dict[str, Any] = {}

    def _initialize_classifiers(self) -> Dict[str, Any]:
        """
        Initialize the standard set of classifiers.

        Returns:
            Dictionary of classifier name -> classifier instance
        """
        return {
            "LogisticRegression": LogisticRegression(
                max_iter=1000,
                random_state=self.config.random_state,
                class_weight="balanced",
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=self.config.random_state,
                class_weight="balanced",
            ),
            "GradientBoosting": GradientBoostingClassifier(
                n_estimators=100, max_depth=5, random_state=self.config.random_state
            ),
            "DecisionTree": DecisionTreeClassifier(
                max_depth=10,
                random_state=self.config.random_state,
                class_weight="balanced",
            ),
            "AdaBoost": AdaBoostClassifier(
                n_estimators=100, random_state=self.config.random_state
            ),
            "XGBoost": XGBClassifier(
                random_state=self.config.random_state,
                n_estimators=100,
                eval_metric="mlogloss",
            ),
            "LightGBM": LGBMClassifier(
                random_state=self.config.random_state,
                n_estimators=100,
                class_weight="balanced",
                verbose=-1,
            ),
            "SVM": SVC(
                probability=True,
                class_weight="balanced",
                decision_function_shape="ovr",
                random_state=self.config.random_state,
            ),
            "KNN": KNeighborsClassifier(),
            "NaiveBayes": GaussianNB(),
        }

    def train_single_model(
        self,
        model_name: str,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Train and evaluate a single classifier.

        This method handles:
        - Optional grid search hyperparameter tuning
        - Model fitting
        - Prediction generation
        - Metrics calculation
        - Logging

        Args:
            model_name: Name of the classifier
            model: Classifier instance
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels

        Returns:
            Dictionary containing evaluation metrics
        """
        logger.info(f"  Training {model_name}...")

        # Normalize to NumPy arrays so training/grid-search doesn't fit with
        # DataFrame feature names and later predict with unnamed arrays.
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train)
        X_test = np.asarray(X_test)
        y_test = np.asarray(y_test)

        with warnings.catch_warnings():
            # LightGBM auto-assigns feature names when fitted on a numpy array,
            # causing Scikit-learn inner routines to throw UserWarnings.
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names",
                category=UserWarning,
            )

            # Perform grid search if enabled
            if self.use_grid_search:
                param_grid = self.grid_search_config.get_params_for_model(model_name)

                if param_grid:
                    logger.info(
                        f"    Performing grid search with {len(param_grid)} hyperparameters..."
                    )

                    grid_search = GridSearchCV(
                        estimator=model,
                        param_grid=param_grid,
                        cv=self.config.cv_folds,
                        scoring=self.config.scoring,
                        n_jobs=self.config.n_jobs,
                        verbose=0,
                        return_train_score=True,
                    )

                    grid_search.fit(X_train, y_train)
                    model = grid_search.best_estimator_
                    best_params = grid_search.best_params_

                    logger.info(f"    Best params: {best_params}")
                    logger.info(f"    Best CV score: {grid_search.best_score_:.4f}")
                else:
                    # No grid search params defined, train normally
                    model.fit(X_train, y_train)
                    best_params = None
            else:
                # Simple training without grid search
                model.fit(X_train, y_train)
                best_params = None

            # Make predictions
            prediction_input = adapt_features_for_model(model, X_test)
            y_pred = model.predict(prediction_input)
            y_pred_proba = (
                model.predict_proba(prediction_input)
                if hasattr(model, "predict_proba")
                else None
            )

        # Calculate metrics
        metrics = self._calculate_metrics(model_name, y_test, y_pred, y_pred_proba)

        # Carry the fitted estimator so the caller can store it
        metrics["fitted_model"] = model

        # Add best params to metrics
        if best_params:
            metrics["best_params"] = best_params

        # Log results
        logger.info(
            f"    Accuracy: {metrics['accuracy']:.4f}, "
            f"F1-Macro: {metrics['f1_macro']:.4f}, "
            f"F1-Weighted: {metrics['f1_weighted']:.4f}"
        )

        return metrics

    def _calculate_metrics(
        self,
        model_name: str,
        y_test: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray],
    ) -> Dict[str, Any]:
        """
        Calculate comprehensive evaluation metrics.

        Args:
            model_name: Name of the model
            y_test: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (if available)

        Returns:
            Dictionary of metrics
        """
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        # ROC-AUC (for multi-class, use ovr strategy)
        try:
            if y_pred_proba is not None:
                roc_auc = roc_auc_score(
                    y_test, y_pred_proba, multi_class="ovr", average="weighted"
                )
            else:
                roc_auc = None
        except Exception:
            roc_auc = None

        # Classification report
        class_report = classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        )

        return {
            "model_name": model_name,
            "accuracy": float(accuracy),
            "f1_macro": float(f1_macro),
            "f1_weighted": float(f1_weighted),
            "roc_auc": float(roc_auc) if roc_auc is not None else None,
            "classification_report": class_report,
        }

    def train_all_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_type: str = "base",
    ) -> None:
        """
        Train all candidate classifiers and select the best one.

        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            model_type: Type of model being trained (for logging)
        """
        logger.info(f"Training {model_type} model")
        logger.info(
            f"  Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}"
        )
        logger.info(f"  Feature dimension: {X_train.shape[1]}")

        results = []

        for model_name, model in self.classifiers.items():
            try:
                metrics = self.train_single_model(
                    model_name, model, X_train, y_train, X_test, y_test
                )
                results.append(metrics)

                # Track best model based on F1-weighted score
                # Use the fitted estimator stored in metrics, not the original instance
                if metrics["f1_weighted"] > self.best_score:
                    self.best_score = metrics["f1_weighted"]
                    self.best_model = metrics["fitted_model"]
                    self.best_model_name = model_name
                    self.best_params = metrics.get("best_params")

            except Exception as e:
                logger.error(f"  Error training {model_name}: {e}")
                continue

        # Store evaluation results
        # Strip non-serialisable fitted_model entries before saving
        serialisable_results = []
        for r in results:
            entry = {k: v for k, v in r.items() if k != "fitted_model"}
            serialisable_results.append(entry)

        self.evaluation_results = {
            "model_type": model_type,
            "best_model": self.best_model_name,
            "best_f1_weighted": self.best_score,
            "best_params": self.best_params,
            "grid_search_enabled": self.use_grid_search,
            "all_models": serialisable_results,
            "train_samples": int(X_train.shape[0]),
            "test_samples": int(X_test.shape[0]),
            "feature_dimension": int(X_train.shape[1]),
        }

        logger.info(
            f"✓ Best model: {self.best_model_name} (F1-Weighted: {self.best_score:.4f})"
        )

    def save_model(
        self,
        output_dir: Path,
        model_config: Dict[str, Any],
        feature_schema: Dict[str, Any],
    ) -> None:
        """
        Save the best model and related artifacts.

        Args:
            output_dir: Directory to save model artifacts
            model_config: Model-specific configuration to save
            feature_schema: Feature schema information
        """
        if self.best_model is None:
            raise ValueError("No model trained yet. Call train_all_models() first.")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        model_path = output_dir / "model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(self.best_model, f)
        logger.info(f"Saved model to {model_path}")

        # Save config (merge with base config)
        config = {
            **model_config,
            "classifier": self.best_model_name,
            "random_state": self.config.random_state,
        }
        config_path = output_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
        logger.info(f"Saved config to {config_path}")

        # Save metrics
        metrics_path = output_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(self.evaluation_results, f, indent=2)
        logger.info(f"Saved metrics to {metrics_path}")

        # Save feature schema
        schema_path = output_dir / "feature_schema.json"
        with open(schema_path, "w") as f:
            json.dump(feature_schema, f, indent=2)
        logger.info(f"Saved feature schema to {schema_path}")

    def load_model(self, model_path: Path) -> Any:
        """
        Load a trained model from disk.

        Args:
            model_path: Path to the model file

        Returns:
            Loaded model instance
        """
        with open(model_path, "rb") as f:
            self.best_model = pickle.load(f)
        logger.info(f"Loaded model from {model_path}")
        return self.best_model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get probability predictions from the best model.

        Args:
            X: Input features

        Returns:
            Probability predictions for each class
        """
        if self.best_model is None:
            raise ValueError("No model trained yet. Call train_all_models() first.")

        model_input = adapt_features_for_model(self.best_model, X)
        return self.best_model.predict_proba(model_input)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Get class predictions from the best model.

        Args:
            X: Input features

        Returns:
            Predicted class labels
        """
        if self.best_model is None:
            raise ValueError("No model trained yet. Call train_all_models() first.")

        model_input = adapt_features_for_model(self.best_model, X)
        return self.best_model.predict(model_input)
