"""Create derived features for churn prediction and customer analytics."""

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_average_monthly_spend(df: pd.DataFrame) -> pd.DataFrame:
    """Compute average monthly spend as TotalCharges / max(tenure, 1)."""
    df = df.copy()
    df["average_monthly_spend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["average_monthly_spend"] = df["average_monthly_spend"].round(2)
    return df


def add_tenure_group(df: pd.DataFrame) -> pd.DataFrame:
    """Bucket tenure into human-readable groups."""
    df = df.copy()
    bins = [0, 12, 24, 48, 60, np.inf]
    labels = ["0-12m", "12-24m", "24-48m", "48-60m", "60+m"]
    df["tenure_group"] = pd.cut(df["tenure"], bins=bins, labels=labels, right=True)
    return df


def _count_services(row: pd.Series) -> int:
    """Count active services for a single customer row (pre-encoding)."""
    count = 0
    for col in SERVICE_COLUMNS:
        if col in row.index:
            val = row[col]
            if isinstance(val, str) and val not in ("No", "No internet service", "No phone service"):
                count += 1
            elif isinstance(val, (int, float)) and val == 1:
                count += 1
    return count


def add_service_count(df: pd.DataFrame) -> pd.DataFrame:
    """Add a column counting how many services each customer subscribes to."""
    df = df.copy()
    df["service_count"] = df.apply(_count_services, axis=1)
    return df


def add_high_value_flag(df: pd.DataFrame, threshold_percentile: float = 75) -> pd.DataFrame:
    """Flag customers whose MonthlyCharges exceed the given percentile."""
    df = df.copy()
    threshold = df["MonthlyCharges"].quantile(threshold_percentile / 100)
    df["high_value_customer"] = (df["MonthlyCharges"] >= threshold).astype(int)
    logger.info("High-value threshold (p%s): %.2f", threshold_percentile, threshold)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run all feature engineering steps.

    Should be called **before** encoding/scaling so that raw column values
    (e.g. string service names) are still available.
    """
    df = add_average_monthly_spend(df)
    df = add_tenure_group(df)
    df = add_service_count(df)
    df = add_high_value_flag(df)
    logger.info("Feature engineering complete — new columns added")
    return df
