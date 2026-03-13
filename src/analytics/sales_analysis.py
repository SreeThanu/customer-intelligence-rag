"""Revenue and sales analytics computed from the customer dataset."""

from typing import Dict

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def revenue_distribution(df: pd.DataFrame) -> Dict[str, float]:
    """Compute descriptive statistics for MonthlyCharges."""
    stats = df["MonthlyCharges"].describe()
    return {
        "mean": round(float(stats["mean"]), 2),
        "median": round(float(df["MonthlyCharges"].median()), 2),
        "std": round(float(stats["std"]), 2),
        "min": round(float(stats["min"]), 2),
        "max": round(float(stats["max"]), 2),
        "total_monthly_revenue": round(float(df["MonthlyCharges"].sum()), 2),
        "total_lifetime_revenue": round(float(df["TotalCharges"].sum()), 2),
    }


def customer_value_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Segment customers by value tier based on MonthlyCharges quartiles."""
    df = df.copy()
    df["value_tier"] = pd.qcut(
        df["MonthlyCharges"], q=4, labels=["Bronze", "Silver", "Gold", "Platinum"]
    )
    summary = (
        df.groupby("value_tier", observed=True)
        .agg(
            customer_count=("MonthlyCharges", "count"),
            avg_monthly=("MonthlyCharges", "mean"),
            avg_tenure=("tenure", "mean"),
            total_revenue=("TotalCharges", "sum"),
            churn_rate=("Churn", "mean"),
        )
        .round(2)
    )
    summary["churn_rate"] = (summary["churn_rate"] * 100).round(1)
    return summary


def top_revenue_segments(
    df: pd.DataFrame, segment_col: str = "segment_label", top_n: int = 5
) -> pd.DataFrame:
    """Return segments ranked by total revenue contribution."""
    if segment_col not in df.columns:
        logger.warning("Column '%s' not found — returning empty DataFrame", segment_col)
        return pd.DataFrame()

    summary = (
        df.groupby(segment_col)
        .agg(
            customer_count=(segment_col, "count"),
            total_revenue=("TotalCharges", "sum"),
            avg_monthly=("MonthlyCharges", "mean"),
        )
        .sort_values("total_revenue", ascending=False)
        .head(top_n)
        .round(2)
    )
    return summary


def generate_sales_summary(df: pd.DataFrame) -> str:
    """Human-readable sales summary for RAG context injection."""
    rev = revenue_distribution(df)
    lines = [
        "=== Sales & Revenue Summary ===",
        f"Total monthly revenue: ${rev['total_monthly_revenue']:,.0f}",
        f"Total lifetime revenue: ${rev['total_lifetime_revenue']:,.0f}",
        f"Average monthly charge: ${rev['mean']:.2f}",
        f"Median monthly charge: ${rev['median']:.2f}",
        f"Customer count: {len(df):,}",
    ]
    return "\n".join(lines)
