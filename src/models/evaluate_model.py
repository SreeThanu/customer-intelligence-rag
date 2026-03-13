"""Model evaluation metrics for binary classification."""

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


def evaluate(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """Compute classification metrics for a fitted model.

    Returns:
        Dictionary with accuracy, precision, recall, f1, and roc_auc.
    """
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred.astype(float)

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
    }
    return metrics


def compare_models(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Create a comparison DataFrame from a dict of {model_name: metrics}."""
    df = pd.DataFrame(results).T
    df.index.name = "model"
    return df.sort_values("roc_auc", ascending=False)
