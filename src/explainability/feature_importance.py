"""Extract and rank feature importances from tree-based models."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_feature_importance(
    model: Any, feature_names: List[str], top_n: int = 15
) -> pd.DataFrame:
    """Extract feature importance from a tree-based model.

    Works with RandomForest, XGBoost, and any model exposing
    ``feature_importances_``.

    Args:
        model: A fitted classifier.
        feature_names: Ordered list of feature names.
        top_n: How many features to return.

    Returns:
        DataFrame with columns ``feature`` and ``importance``, sorted descending.
    """
    importances = model.feature_importances_
    df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False)

    df = df.head(top_n).reset_index(drop=True)
    logger.info("Top %d features extracted", top_n)
    return df


def compare_importances(
    models: Dict[str, Any], feature_names: List[str], top_n: int = 15
) -> pd.DataFrame:
    """Side-by-side feature importance comparison across multiple models.

    Returns:
        Wide DataFrame with one importance column per model.
    """
    frames = {}
    for name, model in models.items():
        imp = get_feature_importance(model, feature_names, top_n=len(feature_names))
        frames[name] = imp.set_index("feature")["importance"]

    combined = pd.DataFrame(frames)
    combined["avg_importance"] = combined.mean(axis=1)
    combined = combined.sort_values("avg_importance", ascending=False).head(top_n)
    return combined


def explain_churn_drivers(importance_df: pd.DataFrame) -> str:
    """Generate a human-readable explanation of what drives churn."""
    lines = ["Key factors influencing customer churn (ranked by importance):\n"]
    for i, row in importance_df.iterrows():
        lines.append(f"  {i + 1}. {row['feature']} — importance: {row['importance']:.4f}")
    return "\n".join(lines)
