"""PCA dimensionality reduction for BERT embeddings.

Provides :class:`PcaPipeline` for fitting per-aspect PCA models
and a :func:`load_pca_model` helper for use during inference.
"""

from .pca_pipeline import PcaPipeline
from .loader import load_pca_model

__all__ = ["PcaPipeline", "load_pca_model"]
