"""
Grid search configuration.

Defines hyperparameter search spaces for all model types used in training.
Supports Logistic Regression, Random Forest, Extra Trees, Gradient Boosting,
Histogram Gradient Boosting, Decision Tree, AdaBoost, MLP, XGBoost, LightGBM,
SVM, KNN, Gaussian Naive Bayes, and Ridge classifiers.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class GridSearchConfig:
    """Configuration for grid search hyperparameter tuning."""

    # Logistic Regression hyperparameters
    logistic_regression_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "C": [0.01, 0.1, 1.0, 10.0],
            "solver": ["lbfgs", "newton-cg", "saga"],
            "max_iter": [1000, 2000],
            "class_weight": ["balanced"],
        }
    )

    # Random Forest hyperparameters
    random_forest_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "class_weight": ["balanced"],
        }
    )

    # Extra Trees hyperparameters
    extra_trees_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "class_weight": ["balanced"],
        }
    )

    # Gradient Boosting hyperparameters
    gradient_boosting_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.1, 0.2],
            "max_depth": [3, 5, 7],
            "subsample": [0.8, 1.0],
        }
    )

    # Histogram Gradient Boosting hyperparameters
    hist_gradient_boosting_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "max_iter": [100, 200, 300],
            "learning_rate": [0.01, 0.1, 0.2],
            "max_depth": [3, 5, 7, None],
            "min_samples_leaf": [20, 40, 80],
            "l2_regularization": [0.0, 0.1, 1.0],
        }
    )

    # Decision Tree hyperparameters
    decision_tree_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "max_depth": [5, 10, 15, 20, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "class_weight": ["balanced"],
        }
    )

    # AdaBoost hyperparameters
    adaboost_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.5, 1.0, 1.5],
        }
    )

    # MLP (for meta-model) hyperparameters
    mlp_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "hidden_layer_sizes": [(32, 16), (64, 32), (64, 32, 16)],
            "alpha": [0.0001, 0.001, 0.01],
            "learning_rate_init": [0.001, 0.01],
        }
    )

    xgboost_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5, 7],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
        }
    )

    lightgbm_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "n_estimators": [200, 300],
            "learning_rate": [0.05, 0.1],
            "num_leaves": [31, 63],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            # drop max_depth — controlled by num_leaves anyway
        }
    )

    # SVM hyperparameters
    svm_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "C": [0.1, 1.0, 10.0, 100.0],
            "kernel": ["rbf", "linear", "poly"],
            "gamma": ["scale", "auto"],
            "class_weight": ["balanced"],
        }
    )

    # KNN hyperparameters
    knn_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "n_neighbors": [3, 5, 7, 11, 15],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan", "minkowski"],
            "algorithm": ["auto"],
        }
    )

    # Gaussian Naive Bayes hyperparameters
    naive_bayes_params: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6],
        }
    )

    def get_params_for_model(self, model_name: str) -> Dict[str, List[Any]]:
        """
        Get grid search parameters for a specific model.

        Args:
            model_name: Name of the model

        Returns:
            Dictionary of hyperparameters to search
        """
        param_mapping = {
            "LogisticRegression": self.logistic_regression_params,
            "RandomForest": self.random_forest_params,
            "ExtraTrees": self.extra_trees_params,
            "GradientBoosting": self.gradient_boosting_params,
            "HistGradientBoosting": self.hist_gradient_boosting_params,
            "DecisionTree": self.decision_tree_params,
            "AdaBoost": self.adaboost_params,
            "MLP": self.mlp_params,
            "XGBoost": self.xgboost_params,
            "LightGBM": self.lightgbm_params,
            "SVM": self.svm_params,
            "KNN": self.knn_params,
            "NaiveBayes": self.naive_bayes_params,
        }
        return param_mapping.get(model_name, {})


__all__ = ["GridSearchConfig"]
