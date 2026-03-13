"""Exploratory Data Analysis helpers — chart generators for the Telco dataset."""

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", palette="muted")


def plot_churn_distribution(df: pd.DataFrame, save_path: Optional[Path] = None) -> plt.Figure:
    """Bar chart of churn vs non-churn counts."""
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["Churn"].value_counts()
    colors = ["#2ecc71", "#e74c3c"]
    ax.bar(["Retained", "Churned"], [counts.get(0, 0), counts.get(1, 0)], color=colors)
    ax.set_title("Customer Churn Distribution")
    ax.set_ylabel("Count")
    for i, v in enumerate([counts.get(0, 0), counts.get(1, 0)]):
        ax.text(i, v + 30, str(v), ha="center", fontweight="bold")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_tenure_vs_churn(df: pd.DataFrame, save_path: Optional[Path] = None) -> plt.Figure:
    """Box plot of tenure grouped by churn status."""
    fig, ax = plt.subplots(figsize=(7, 4))
    churn_map = {0: "Retained", 1: "Churned"}
    plot_df = df.copy()
    plot_df["Churn_Label"] = plot_df["Churn"].map(churn_map)
    sns.boxplot(data=plot_df, x="Churn_Label", y="tenure", ax=ax, palette=["#2ecc71", "#e74c3c"])
    ax.set_title("Tenure by Churn Status")
    ax.set_xlabel("")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_contract_vs_churn(df: pd.DataFrame, save_path: Optional[Path] = None) -> plt.Figure:
    """Stacked bar chart of contract type vs churn."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ct = pd.crosstab(df["Contract"], df["Churn"], normalize="index")
    ct.columns = ["Retained", "Churned"]
    ct.plot(kind="bar", stacked=True, ax=ax, color=["#2ecc71", "#e74c3c"])
    ax.set_title("Churn Rate by Contract Type")
    ax.set_ylabel("Proportion")
    ax.set_xlabel("")
    ax.legend(title="")
    plt.xticks(rotation=0)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, save_path: Optional[Path] = None) -> plt.Figure:
    """Correlation heatmap for numeric columns."""
    numeric_df = df.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(12, 9))
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, linewidths=0.5)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def generate_eda_summary(df: pd.DataFrame) -> str:
    """Return a textual summary of key EDA findings."""
    total = len(df)
    churn_rate = df["Churn"].mean() * 100

    month_to_month_churn = (
        df[df["Contract"] == "Month-to-month"]["Churn"].mean() * 100
        if "Contract" in df.columns
        else None
    )

    avg_tenure_churned = df[df["Churn"] == 1]["tenure"].mean()
    avg_tenure_retained = df[df["Churn"] == 0]["tenure"].mean()

    lines = [
        f"Total customers: {total}",
        f"Overall churn rate: {churn_rate:.1f}%",
        f"Avg tenure (churned): {avg_tenure_churned:.1f} months",
        f"Avg tenure (retained): {avg_tenure_retained:.1f} months",
    ]
    if month_to_month_churn is not None:
        lines.append(f"Month-to-month churn rate: {month_to_month_churn:.1f}%")

    summary = "\n".join(lines)
    logger.info("EDA summary generated")
    return summary
