"""KMeans-based customer segmentation."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)

SEGMENT_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "service_count"]

SEGMENT_DESCRIPTIONS: Dict[str, str] = {
    "high_value_loyal": "Long tenure, high spend, many services — lowest churn risk.",
    "new_high_spend": "Short tenure but high monthly charges — watch for early churn.",
    "budget_stable": "Low spend, moderate tenure — price-sensitive but stable.",
    "at_risk": "Medium tenure, declining engagement — proactive retention needed.",
}


def segment_customers(
    df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, KMeans, StandardScaler, List[str]]:
    """Run KMeans clustering and attach segment labels.

    Args:
        df: DataFrame that already has ``service_count`` (post feature-engineering).
        n_clusters: Number of clusters.
        random_state: Seed for reproducibility.

    Returns:
        - DataFrame with ``segment`` and ``segment_label`` columns.
        - Fitted KMeans model.
        - Fitted scaler.
        - List of segment description strings.
    """
    features = [c for c in SEGMENT_FEATURES if c in df.columns]
    if not features:
        raise ValueError(f"None of {SEGMENT_FEATURES} found in DataFrame")

    df = df.copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(df[features])

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    df["segment"] = kmeans.fit_predict(X)

    cluster_means = df.groupby("segment")[features].mean()
    sorted_clusters = cluster_means.sort_values("TotalCharges", ascending=False).index.tolist()

    label_names = list(SEGMENT_DESCRIPTIONS.keys())
    cluster_to_label = {}
    for i, cluster_id in enumerate(sorted_clusters):
        label = label_names[i] if i < len(label_names) else f"segment_{cluster_id}"
        cluster_to_label[cluster_id] = label

    df["segment_label"] = df["segment"].map(cluster_to_label)

    descriptions = []
    for cluster_id in sorted(df["segment"].unique()):
        label = cluster_to_label[cluster_id]
        desc = SEGMENT_DESCRIPTIONS.get(label, "")
        mean_vals = cluster_means.loc[cluster_id]
        descriptions.append(
            f"Segment {cluster_id} ({label}): {desc} "
            f"[avg tenure={mean_vals.get('tenure', 0):.0f}, "
            f"avg monthly=${mean_vals.get('MonthlyCharges', 0):.0f}, "
            f"avg total=${mean_vals.get('TotalCharges', 0):.0f}]"
        )

    logger.info("Segmentation complete — %d clusters", n_clusters)
    return df, kmeans, scaler, descriptions
