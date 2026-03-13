"""Train RandomForest and XGBoost classifiers for churn prediction."""

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.models.evaluate_model import evaluate
from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

TARGET = "Churn"


def _split(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def train_random_forest(
    df: pd.DataFrame, **rf_kwargs: Any
) -> Tuple[RandomForestClassifier, Dict[str, float], pd.DataFrame, pd.Series]:
    """Train a RandomForestClassifier and return model + metrics."""
    X_train, X_test, y_train, y_test = _split(df)

    params = dict(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    params.update(rf_kwargs)
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    metrics = evaluate(model, X_test, y_test)
    logger.info("RandomForest — %s", metrics)
    return model, metrics, X_test, y_test


def train_xgboost(
    df: pd.DataFrame, **xgb_kwargs: Any
) -> Tuple[XGBClassifier, Dict[str, float], pd.DataFrame, pd.Series]:
    """Train an XGBClassifier and return model + metrics."""
    X_train, X_test, y_train, y_test = _split(df)

    params = dict(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
        use_label_encoder=False,
    )
    params.update(xgb_kwargs)
    model = XGBClassifier(**params)
    model.fit(X_train, y_train, verbose=False)

    metrics = evaluate(model, X_test, y_test)
    logger.info("XGBoost — %s", metrics)
    return model, metrics, X_test, y_test


def train_and_save_best(df: pd.DataFrame) -> Tuple[Any, str, Dict[str, float]]:
    """Train both models, persist the best one, and return it.

    Returns:
        Tuple of (best_model, model_name, metrics).
    """
    rf_model, rf_metrics, _, _ = train_random_forest(df)
    xgb_model, xgb_metrics, _, _ = train_xgboost(df)

    if xgb_metrics["roc_auc"] >= rf_metrics["roc_auc"]:
        best_model, best_name, best_metrics = xgb_model, "xgboost", xgb_metrics
    else:
        best_model, best_name, best_metrics = rf_model, "random_forest", rf_metrics

    model_dir = settings.model_dir
    model_dir.mkdir(parents=True, exist_ok=True)

    path = model_dir / f"{best_name}_churn.joblib"
    joblib.dump(best_model, path)
    logger.info("Saved best model (%s) to %s", best_name, path)

    # Also save both models for explainability
    joblib.dump(rf_model, model_dir / "random_forest_churn.joblib")
    joblib.dump(xgb_model, model_dir / "xgboost_churn.joblib")

    return best_model, best_name, best_metrics
