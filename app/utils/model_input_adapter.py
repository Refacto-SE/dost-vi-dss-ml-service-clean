"""Utilities for aligning runtime model inputs with fitted feature names."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def adapt_features_for_model(model: Any, X: Any) -> Any:
    """Adapt feature input to match estimator feature names when available.

    Some sklearn-compatible estimators (including ``LGBMClassifier``) store
    ``feature_names_in_`` after fitting on a pandas DataFrame. Passing a raw
    numpy array later triggers warnings like:

    "X does not have valid feature names, but <Estimator> was fitted with
    feature names"

    This helper converts array-like input back into a DataFrame with the same
    column names, when safe to do so.

    Args:
        model: Fitted estimator.
        X: Inference input (numpy array, DataFrame, or array-like).

    Returns:
        Adapted input compatible with model expectations.
    """
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None:
        return X

    columns = [str(c) for c in list(feature_names)]

    if isinstance(X, pd.DataFrame):
        # Reorder columns if all expected columns are present.
        if columns and all(col in X.columns for col in columns):
            return X.loc[:, columns]
        return X

    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    if arr.ndim == 2 and arr.shape[1] == len(columns):
        return pd.DataFrame(arr, columns=columns)

    # Shape mismatch: keep original input and let estimator raise a clear error.
    return X
