"""Load and perform initial cleaning of the Telco Customer Churn dataset."""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

TELCO_CSV = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_telco_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the Telco churn CSV and apply basic cleaning.

    Args:
        path: Override path to CSV file. Falls back to ``data/raw/``.

    Returns:
        Cleaned DataFrame ready for preprocessing.
    """
    if path is None:
        path = settings.raw_dir / TELCO_CSV
    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_count = df["TotalCharges"].isna().sum()
    if missing_count > 0:
        logger.info("Filling %d missing TotalCharges with median", missing_count)
        df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    logger.info("Dataset loaded: %d rows, %d columns", *df.shape)
    return df


def save_processed(df: pd.DataFrame, filename: str = "telco_processed.csv") -> Path:
    """Persist a processed DataFrame to the processed directory."""
    out = settings.processed_dir / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info("Saved processed data to %s", out)
    return out


def generate_synthetic_telco_data(n_rows: int = 7043, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic Telco churn dataset for demo purposes.

    Useful when the real CSV is not available.
    """
    rng = np.random.RandomState(seed)

    df = pd.DataFrame()
    df["gender"] = rng.choice(["Male", "Female"], n_rows)
    df["SeniorCitizen"] = rng.choice([0, 1], n_rows, p=[0.84, 0.16])
    df["Partner"] = rng.choice(["Yes", "No"], n_rows)
    df["Dependents"] = rng.choice(["Yes", "No"], n_rows, p=[0.30, 0.70])
    df["tenure"] = rng.randint(0, 73, n_rows)
    df["PhoneService"] = rng.choice(["Yes", "No"], n_rows, p=[0.90, 0.10])
    df["MultipleLines"] = rng.choice(
        ["Yes", "No", "No phone service"], n_rows, p=[0.42, 0.48, 0.10]
    )
    df["InternetService"] = rng.choice(
        ["DSL", "Fiber optic", "No"], n_rows, p=[0.34, 0.44, 0.22]
    )
    df["OnlineSecurity"] = rng.choice(
        ["Yes", "No", "No internet service"], n_rows, p=[0.29, 0.49, 0.22]
    )
    df["OnlineBackup"] = rng.choice(
        ["Yes", "No", "No internet service"], n_rows, p=[0.34, 0.44, 0.22]
    )
    df["DeviceProtection"] = rng.choice(
        ["Yes", "No", "No internet service"], n_rows, p=[0.34, 0.44, 0.22]
    )
    df["TechSupport"] = rng.choice(
        ["Yes", "No", "No internet service"], n_rows, p=[0.29, 0.49, 0.22]
    )
    df["StreamingTV"] = rng.choice(
        ["Yes", "No", "No internet service"], n_rows, p=[0.38, 0.40, 0.22]
    )
    df["StreamingMovies"] = rng.choice(
        ["Yes", "No", "No internet service"], n_rows, p=[0.39, 0.39, 0.22]
    )
    df["Contract"] = rng.choice(
        ["Month-to-month", "One year", "Two year"], n_rows, p=[0.55, 0.21, 0.24]
    )
    df["PaperlessBilling"] = rng.choice(["Yes", "No"], n_rows, p=[0.59, 0.41])
    df["PaymentMethod"] = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        n_rows,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    base_charge = 20 + rng.exponential(35, n_rows)
    fiber_mask = df["InternetService"] == "Fiber optic"
    base_charge[fiber_mask] += 20
    df["MonthlyCharges"] = np.round(np.clip(base_charge, 18.25, 118.75), 2)
    df["TotalCharges"] = np.round(df["MonthlyCharges"] * df["tenure"] + rng.normal(0, 50, n_rows), 2)
    df["TotalCharges"] = df["TotalCharges"].clip(lower=0)

    churn_prob = np.full(n_rows, 0.15)
    churn_prob[df["Contract"] == "Month-to-month"] += 0.25
    churn_prob[df["InternetService"] == "Fiber optic"] += 0.10
    churn_prob[df["tenure"] < 12] += 0.10
    churn_prob[df["MonthlyCharges"] > 70] += 0.05
    churn_prob = np.clip(churn_prob, 0, 0.95)
    df["Churn"] = (rng.random(n_rows) < churn_prob).astype(int)

    logger.info("Generated synthetic dataset: %d rows", n_rows)
    return df
