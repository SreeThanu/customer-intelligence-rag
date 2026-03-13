"""Encoding and scaling transformations for the Telco churn dataset."""

from typing import Tuple

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)

BINARY_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

MULTI_CATEGORY_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def label_encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Apply label encoding to binary categorical columns."""
    df = df.copy()
    le = LabelEncoder()
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = le.fit_transform(df[col])
            logger.debug("Label-encoded column: %s", col)
    return df


def one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode multi-category columns and drop originals."""
    present = [c for c in MULTI_CATEGORY_COLS if c in df.columns]
    df = pd.get_dummies(df, columns=present, drop_first=True, dtype=int)
    logger.info("One-hot encoded %d columns", len(present))
    return df


def scale_features(
    df: pd.DataFrame, fit: bool = True, scaler: StandardScaler | None = None
) -> Tuple[pd.DataFrame, StandardScaler]:
    """Standardize numeric columns.

    Args:
        df: Input DataFrame.
        fit: Whether to fit a new scaler or use an existing one.
        scaler: Pre-fitted scaler (used when ``fit=False``).

    Returns:
        Tuple of transformed DataFrame and the scaler instance.
    """
    df = df.copy()
    cols = [c for c in NUMERIC_COLS if c in df.columns]
    if fit or scaler is None:
        scaler = StandardScaler()
        df[cols] = scaler.fit_transform(df[cols])
        logger.info("Fitted and applied StandardScaler to %s", cols)
    else:
        df[cols] = scaler.transform(df[cols])
        logger.info("Applied existing scaler to %s", cols)
    return df, scaler


def preprocess_pipeline(df: pd.DataFrame) -> Tuple[pd.DataFrame, StandardScaler]:
    """Run the full preprocessing pipeline: encode → scale."""
    df = label_encode_binary(df)
    df = one_hot_encode(df)
    df, scaler = scale_features(df)
    logger.info("Preprocessing complete — shape: %s", df.shape)
    return df, scaler
