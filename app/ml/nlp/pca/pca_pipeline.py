"""PCA dimensionality reduction pipeline for BERT embeddings.

Fits a separate ``sklearn.decomposition.PCA`` per aspect, persists each
fitted model to ``trained_models/pca_models/{aspect}_pca.pkl``, and
replaces the ``{aspect}_bert_embeddings`` columns in the DataFrame with
50-dimensional reduced vectors.
"""

import ast
import logging
import pickle
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .config import PCA_MODELS_DIR, PCA_N_COMPONENTS

logger = logging.getLogger(__name__)


class PcaPipeline:
    """Fit per-aspect PCA models and reduce BERT embeddings in a DataFrame.

    Usage::

        pipeline = PcaPipeline()
        df = pipeline.fit_transform(df, aspects=["marketing", "technological", ...])

    After the call each ``{aspect}_bert_embeddings`` column contains lists of
    length ``PCA_N_COMPONENTS`` (default 50) instead of the original 384.
    """

    def __init__(self, n_components: int = PCA_N_COMPONENTS) -> None:
        self.n_components = n_components
        self._pca_models_dir = PCA_MODELS_DIR

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def fit_transform(
        self,
        df: pd.DataFrame,
        aspects: List[str],
    ) -> pd.DataFrame:
        """Fit a PCA model per aspect and reduce embedding columns in *df*.

        Args:
            df:      DataFrame containing ``{aspect}_bert_embeddings`` columns
                     with 384-dimensional BERT vectors (stored as lists or
                     string-encoded lists).
            aspects: List of aspect names (e.g. ``["marketing", "technological"]``).

        Returns:
            Updated DataFrame where each ``{aspect}_bert_embeddings`` column
            holds 50-dimensional lists.
        """
        self._pca_models_dir.mkdir(parents=True, exist_ok=True)
        result = df.copy()

        for aspect in aspects:
            col = f"{aspect}_bert_embeddings"
            if col not in result.columns:
                logger.warning(
                    "Column '%s' not found — skipping aspect '%s'", col, aspect
                )
                continue

            logger.info("Fitting PCA for aspect '%s' …", aspect)

            # Parse embeddings → (N, 384) array
            matrix = self._parse_embedding_column(result[col])
            logger.info("  Input shape:  %s", matrix.shape)

            # Fit & transform
            n_components = min(self.n_components, matrix.shape[0], matrix.shape[1])
            if n_components < self.n_components:
                logger.warning(
                    "  Requested %d components but only %d samples/features available; "
                    "using %d.",
                    self.n_components,
                    n_components,
                    n_components,
                )

            pca = PCA(n_components=n_components, random_state=42)
            reduced = pca.fit_transform(matrix)  # (N, n_components)
            logger.info(
                "  Reduced shape: %s (explained variance: %.2f%%)",
                reduced.shape,
                pca.explained_variance_ratio_.sum() * 100,
            )

            # Save the fitted model
            model_path = self._model_path(aspect)
            self._save_pca(pca, model_path)
            logger.info("  Saved PCA model → %s", model_path)

            # Write reduced vectors back into the column as plain Python lists
            result[col] = [row.tolist() for row in reduced]

        return result

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _model_path(self, aspect: str) -> Path:
        return self._pca_models_dir / f"{aspect}_pca.pkl"

    @staticmethod
    def _save_pca(pca: PCA, path: Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(pca, fh)

    @staticmethod
    def _parse_embedding_column(series: pd.Series) -> np.ndarray:
        """Convert a Series of string/list embeddings to a 2-D numpy array."""

        def _parse_one(val):
            if isinstance(val, (list, np.ndarray)):
                return np.array(val, dtype=np.float32)
            return np.array(ast.literal_eval(val), dtype=np.float32)

        return np.stack([_parse_one(v) for v in series])
