"""Inference module — load a trained model and predict churn for new customers."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_model(name: str = "xgboost_churn") -> Any:
    """Load a persisted model from the models directory.

    Args:
        name: Model filename without extension.
    """
    path = settings.model_dir / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}")
    model = joblib.load(path)
    logger.info("Loaded model from %s", path)
    return model


def predict_single(
    model: Any,
    features: Dict[str, Any],
    feature_columns: List[str],
) -> Tuple[int, float]:
    """Predict churn for a single customer.

    Args:
        model: Fitted sklearn/xgboost classifier.
        features: Mapping of feature name → value.
        feature_columns: Ordered column list matching the training data.

    Returns:
        (predicted_label, churn_probability)
    """
    row = pd.DataFrame([features])
    for col in feature_columns:
        if col not in row.columns:
            row[col] = 0
    row = row[feature_columns]

    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0][1])
    return prediction, round(probability, 4)


def predict_batch(
    model: Any,
    df: pd.DataFrame,
    feature_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Add churn predictions and probabilities to a DataFrame."""
    df = df.copy()
    if feature_columns:
        X = df[feature_columns]
    else:
        X = df.select_dtypes(include="number")

    df["churn_prediction"] = model.predict(X)
    df["churn_probability"] = model.predict_proba(X)[:, 1].round(4)
    logger.info("Batch prediction complete for %d rows", len(df))
    return df
