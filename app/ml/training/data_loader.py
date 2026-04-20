"""
Data loader module for hierarchical ML pipeline.

Handles data loading, label preparation, and train-test splitting.
Feature engineering is delegated to app/ml/features module.
Target variable is driven by TargetConfig (Status or rate_of_refund_class).
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.ml.training.config.target_config import TargetConfig
from app.ml.training.utils.embedding_utils import parse_embedding
from app.ml.training.utils.label_utils import (
    derive_label_from_aspect_targets,
    log_class_distribution,
)
from app.core.config import settings

logger = logging.getLogger(__name__)


class DataLoader:
    """Handles data loading and train-test splitting for hierarchical model training.

    This class loads processed data (with features already engineered) and prepares:
    - BERT embeddings for each aspect
    - Engineered organizational features
    - Target labels (determined by TargetConfig)

    Note: Feature engineering (encoding, scaling) should be done via
    app/ml/features pipeline before using this loader.
    """

    ASPECTS = settings.EXPECTED_ASPECTS

    # Per-aspect target column names in train.csv / engineered_features.csv
    ASPECT_TARGET_COLUMNS: Dict[str, str] = {
        aspect: f"target_{aspect}" for aspect in settings.EXPECTED_ASPECTS
    }

    # Valid label values for per-aspect targets
    VALID_ASPECT_LABELS = ["low", "medium", "high"]

    # Organizational feature columns — must match OrganizationalFeatureBuilder.ORGANIZATIONAL_FEATURES
    ORGANIZATIONAL_FEATURES = settings.ORGANIZATIONAL_FEATURES

    def __init__(
        self,
        data_path: str,
        target_config: Optional[TargetConfig] = None,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        """Initialize the data loader.

        Args:
            data_path: Path to the processed CSV file (with engineered features)
            target_config: Target variable configuration (defaults to Status)
            test_size: Fraction of data to use for testing
            random_state: Random seed for reproducibility
        """
        self.data_path = Path(data_path)
        self.target_config = target_config or TargetConfig()
        self.test_size = test_size
        self.random_state = random_state

        self.df: Optional[pd.DataFrame] = None

        # Store processed data
        self.aspect_embeddings: Dict[str, np.ndarray] = {}
        self.organizational_features: Optional[np.ndarray] = None
        self.labels: Optional[np.ndarray] = None
        self.label_classes: Optional[np.ndarray] = None

        # Train-test splits
        self.splits: Dict[str, Tuple[Any, ...]] = {}

    def load_data(self) -> None:
        """Load and perform initial data cleaning."""
        logger.info(f"Loading data from {self.data_path}")
        logger.info(f"Target variable: {self.target_config.target.value}")

        self.df = pd.read_csv(self.data_path)
        logger.info(
            f"Loaded {len(self.df)} samples with {len(self.df.columns)} features"
        )

        # Drop unnecessary columns if present
        cols_to_drop = ["is_repeater"]
        cols_present = [c for c in cols_to_drop if c in self.df.columns]
        if cols_present:
            self.df.drop(columns=cols_present, inplace=True)
            logger.info(f"Dropped columns: {cols_present}")

        # For status target, rows with missing status cannot be used.
        # For rate_of_refund target, labels are prepared later with aspect-first fallback,
        # so we intentionally keep rows even when rate_of_refund is missing.
        if self.target_config.is_status_target:
            target_col = self.target_config.label_column
            initial_count = len(self.df)
            self.df.dropna(subset=[target_col], inplace=True)
            dropped_count = initial_count - len(self.df)
            if dropped_count > 0:
                logger.warning(
                    f"Dropped {dropped_count} rows with missing {target_col}"
                )
        else:
            rate_col = self.target_config.rate_of_refund_column
            missing_rate = (
                int(self.df[rate_col].isna().sum()) if rate_col in self.df else 0
            )
            if missing_rate > 0:
                logger.info(
                    "Retaining %d row(s) with missing %s for aspect-first label derivation",
                    missing_rate,
                    rate_col,
                )

        logger.info(f"Dataset shape after cleaning: {self.df.shape}")

    def prepare_aspect_embeddings(self) -> None:
        """Extract BERT embeddings for each aspect."""
        if self.df is None:
            raise ValueError("Data must be loaded first. Call load_data().")

        logger.info("Preparing aspect-specific BERT embeddings")

        for aspect in self.ASPECTS:
            embedding_col = f"{aspect}_bert_embeddings"

            if embedding_col not in self.df.columns:
                raise ValueError(f"Missing embedding column: {embedding_col}")

            embeddings = np.array(
                [parse_embedding(emb) for emb in self.df[embedding_col]]
            )

            self.aspect_embeddings[aspect] = embeddings
            logger.info(f"  {aspect}: {embeddings.shape}")

    def prepare_organizational_features(self) -> None:
        """Extract already-engineered organizational features from the CSV.

        The FeaturePipeline (app/ml/features) has already encoded and scaled
        these columns before writing engineered_features.csv.  Here we simply
        select them as plain numerics — no re-encoding or re-scaling.
        """
        if self.df is None:
            raise ValueError("Data must be loaded first. Call load_data().")

        logger.info("Extracting pre-engineered organizational features")

        available = [f for f in self.ORGANIZATIONAL_FEATURES if f in self.df.columns]
        if not available:
            raise ValueError(
                "No organizational feature columns found in dataset. "
                "Ensure the FeaturePipeline has been run to produce engineered_features.csv."
            )

        org_array = self.df[available].to_numpy(dtype=float)
        self.organizational_features = org_array
        logger.info(f"  Organizational features shape: {org_array.shape}")

    def prepare_labels(self) -> None:
        """Prepare target labels based on the active TargetConfig."""
        if self.df is None:
            raise ValueError("Data must be loaded first. Call load_data().")

        if self.target_config.is_status_target:
            self._prepare_status_labels()
        else:
            self._prepare_rate_of_refund_labels()

    def _prepare_status_labels(self) -> None:
        """Prepare Status as the target variable."""
        if self.df is None:
            raise ValueError("df is None")

        status_col = self.target_config.status_column
        logger.info(f"Preparing target labels (target: {status_col})")

        if status_col not in self.df.columns:
            raise ValueError(
                f"Column '{status_col}' not found in dataset. "
                "Cannot prepare status target labels."
            )

        label_classes_array = self.df[status_col].unique()
        self.label_classes = label_classes_array
        logger.info(f"  Target classes: {label_classes_array}")

        label_to_idx = {label: idx for idx, label in enumerate(label_classes_array)}
        self.labels = np.array([label_to_idx[label] for label in self.df[status_col]])

        if self.labels is not None and self.label_classes is not None:
            log_class_distribution(self.labels, self.label_classes)

    def _prepare_rate_of_refund_labels(self) -> None:
        """Prepare rate_of_refund classification as the target variable."""
        if self.df is None:
            raise ValueError("df is None")

        logger.info("Preparing target labels (target: rate_of_refund_class)")

        col = self.target_config.rate_of_refund_column
        has_rate_column = col in self.df.columns
        available_aspect_target_cols = [
            target_col
            for target_col in self.ASPECT_TARGET_COLUMNS.values()
            if target_col in self.df.columns
        ]

        if not has_rate_column and not available_aspect_target_cols:
            raise ValueError(
                "Cannot prepare rate_of_refund target labels. "
                f"Expected '{col}' and/or per-aspect target columns."
            )

        derived_labels: list[str] = []
        valid_mask: list[bool] = []
        sourced_from_aspects = 0
        sourced_from_rate = 0

        for _, row in self.df.iterrows():
            label = derive_label_from_aspect_targets(
                row,
                self.ASPECT_TARGET_COLUMNS,
                self.VALID_ASPECT_LABELS,
                self.target_config.rate_of_refund_class_labels,
            )
            if label is not None:
                sourced_from_aspects += 1
            elif has_rate_column and pd.notna(row[col]):
                label = self.target_config.classify_rate_of_refund(float(row[col]))
                sourced_from_rate += 1

            if label is not None:
                derived_labels.append(label)
                valid_mask.append(True)
            else:
                valid_mask.append(False)

        dropped_count = len(self.df) - len(derived_labels)
        if dropped_count > 0:
            logger.warning(
                "Dropped %d row(s) with no usable label source (missing per-aspect targets and %s)",
                dropped_count,
                col,
            )

        self.df = self.df.loc[pd.Series(valid_mask, index=self.df.index)].reset_index(
            drop=True
        )

        self.label_classes = np.array(self.target_config.rate_of_refund_class_labels)
        label_to_idx = {
            label: idx
            for idx, label in enumerate(self.target_config.rate_of_refund_class_labels)
        }
        self.labels = np.array([label_to_idx[label] for label in derived_labels])

        logger.info(
            f"  Thresholds: Low < {self.target_config.rate_of_refund_low_threshold}% | "
            f"Medium < {self.target_config.rate_of_refund_medium_threshold}% | "
            f"High >= {self.target_config.rate_of_refund_medium_threshold}%"
        )
        logger.info(
            "  Label source usage: per-aspect=%d, rate_of_refund=%d",
            sourced_from_aspects,
            sourced_from_rate,
        )
        if self.labels is not None and self.label_classes is not None:
            log_class_distribution(self.labels, self.label_classes)

    def create_splits(self) -> None:
        """Create stratified train-test splits for all data sources."""
        logger.info(f"Creating train-test splits (test_size={self.test_size})")

        if self.labels is None:
            raise ValueError("Labels not prepared. Call prepare_labels() first.")

        if self.df is None:
            raise ValueError("Data must be loaded first. Call load_data().")

        # Create indices for splitting (stratify on global labels for consistency)
        indices = np.arange(len(self.labels))
        train_idx, test_idx = train_test_split(
            indices,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=self.labels,
        )

        label_to_idx = {
            label: idx for idx, label in enumerate(self.VALID_ASPECT_LABELS)
        }

        # Split aspect embeddings — use per-aspect target column when available
        for aspect, embeddings in self.aspect_embeddings.items():
            X_train = embeddings[train_idx]
            X_test = embeddings[test_idx]

            target_col = self.ASPECT_TARGET_COLUMNS.get(aspect)
            if target_col and target_col in self.df.columns:
                normalized_labels = (
                    self.df[target_col].astype("string").str.strip().str.lower()
                )
                valid_mask = normalized_labels.isin(self.VALID_ASPECT_LABELS)

                if bool(valid_mask.all()):
                    aspect_labels = np.array(
                        [label_to_idx[v] for v in normalized_labels.tolist()]
                    )
                    y_train = aspect_labels[train_idx]
                    y_test = aspect_labels[test_idx]
                    logger.info(
                        f"  {aspect}: using per-aspect target column '{target_col}'"
                    )
                else:
                    invalid_count = int((~valid_mask).sum())
                    y_train = self.labels[train_idx]
                    y_test = self.labels[test_idx]
                    logger.warning(
                        "  %s: target column '%s' has %d invalid/missing labels — "
                        "falling back to global labels",
                        aspect,
                        target_col,
                        invalid_count,
                    )
            else:
                # Fall back to global labels if column not present
                y_train = self.labels[train_idx]
                y_test = self.labels[test_idx]
                logger.warning(
                    f"  {aspect}: target column '{target_col}' not found — "
                    "falling back to global labels"
                )

            self.splits[f"{aspect}_aspect"] = (X_train, X_test, y_train, y_test)
            logger.info(f"  {aspect}: train={X_train.shape}, test={X_test.shape}")

        # Split organizational features — unchanged, uses global labels
        if self.organizational_features is None:
            raise ValueError("Organizational features not prepared.")

        X_train_org = self.organizational_features[train_idx]
        X_test_org = self.organizational_features[test_idx]
        y_train_org = self.labels[train_idx]
        y_test_org = self.labels[test_idx]

        self.splits["organizational"] = (
            X_train_org,
            X_test_org,
            y_train_org,
            y_test_org,
        )
        logger.info(
            f"  organizational: train={X_train_org.shape}, test={X_test_org.shape}"
        )

    def prepare_all(self) -> None:
        """Run complete data preparation pipeline."""
        self.load_data()
        self.prepare_aspect_embeddings()
        self.prepare_labels()

        # Drop the configured target columns after labels are prepared so they
        # cannot be used as input features.
        target_config = getattr(self, "target_config", TargetConfig())
        cols_to_drop = [
            target_config.status_column,
            target_config.rate_of_refund_column,
        ]
        if self.df is not None:
            for col in cols_to_drop:
                if col in self.df.columns:
                    self.df.drop(columns=[col], inplace=True)
                    logger.info(f"Dropped target column: {col}")

        self.prepare_organizational_features()
        self.create_splits()

        logger.info("Data preparation complete!")

    def get_split(
        self, name: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Get train-test split for a specific data source.

        Args:
            name: Name of the split (e.g., 'marketing_aspect', 'organizational')

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        if name not in self.splits:
            raise ValueError(
                f"Split '{name}' not found. Available: {list(self.splits.keys())}"
            )

        return self.splits[name]

    def get_label_classes(self) -> np.ndarray:
        """Get target label classes.

        Returns:
            Array of unique label classes
        """
        if self.label_classes is None:
            raise ValueError("Labels not prepared. Call prepare_labels() first.")

        return self.label_classes
