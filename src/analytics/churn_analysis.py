"""Churn-focused analytics — rates, segments, and risk identification."""

from typing import Dict, List

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def churn_rate(df: pd.DataFrame) -> Dict[str, float]:
    """Overall churn rate and counts."""
    total = len(df)
    churned = int(df["Churn"].sum())
    return {
        "total_customers": total,
        "churned": churned,
        "retained": total - churned,
        "churn_rate_pct": round(churned / total * 100, 2),
    }


def churn_by_segment(
    df: pd.DataFrame, segment_col: str = "segment_label"
) -> pd.DataFrame:
    """Churn rate broken down by customer segment."""
    if segment_col not in df.columns:
        logger.warning("Column '%s' not found — returning empty DataFrame", segment_col)
        return pd.DataFrame()

    summary = (
        df.groupby(segment_col)
        .agg(
            count=(segment_col, "count"),
            churned=("Churn", "sum"),
            churn_rate=("Churn", "mean"),
        )
        .round(4)
    )
    summary["churn_rate_pct"] = (summary["churn_rate"] * 100).round(1)
    return summary.sort_values("churn_rate_pct", ascending=False)


def churn_by_contract(df: pd.DataFrame) -> pd.DataFrame:
    """Churn rates grouped by contract type."""
    if "Contract" not in df.columns:
        return pd.DataFrame()
    return (
        df.groupby("Contract")
        .agg(count=("Churn", "count"), churn_rate=("Churn", "mean"))
        .assign(churn_rate_pct=lambda x: (x["churn_rate"] * 100).round(1))
        .sort_values("churn_rate_pct", ascending=False)
    )


def high_risk_customers(
    df: pd.DataFrame,
    probability_col: str = "churn_probability",
    threshold: float = 0.7,
    top_n: int = 20,
) -> pd.DataFrame:
    """Identify highest-risk customers from prediction output.

    Expects the DataFrame to contain a churn probability column
    (added by ``predict.predict_batch``).
    """
    if probability_col not in df.columns:
        logger.warning("Column '%s' not found — cannot identify high-risk customers", probability_col)
        return pd.DataFrame()

    high_risk = (
        df[df[probability_col] >= threshold]
        .sort_values(probability_col, ascending=False)
        .head(top_n)
    )
    logger.info(
        "Identified %d high-risk customers (threshold=%.2f)", len(high_risk), threshold
    )
    return high_risk


def generate_churn_summary(df: pd.DataFrame) -> str:
    """Textual churn summary for RAG context injection."""
    cr = churn_rate(df)
    lines = [
        "=== Churn Analysis Summary ===",
        f"Total customers: {cr['total_customers']:,}",
        f"Churned: {cr['churned']:,} ({cr['churn_rate_pct']:.1f}%)",
        f"Retained: {cr['retained']:,}",
    ]

    if "Contract" in df.columns:
        by_contract = churn_by_contract(df)
        lines.append("\nChurn by contract type:")
        for idx, row in by_contract.iterrows():
            lines.append(f"  {idx}: {row['churn_rate_pct']:.1f}%")

    return "\n".join(lines)
