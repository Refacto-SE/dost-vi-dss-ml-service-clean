"""Embedding helper utilities for the training pipeline."""

import ast
from typing import Any

import numpy as np


def parse_embedding(embedding_str: Any) -> np.ndarray:
    """Convert string representation of embeddings to a numpy array.

    Args:
        embedding_str: String representation of a list, or an actual list/array.

    Returns:
        Numpy array of embeddings.
    """
    if isinstance(embedding_str, str):
        return np.array(ast.literal_eval(embedding_str))
    return np.array(embedding_str)
