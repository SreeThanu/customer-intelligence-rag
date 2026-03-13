"""
Customer Intelligence System — Streamlit Dashboard
====================================================
Main entry point: ``streamlit run app/streamlit_app.py``
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path so ``src.*`` imports work.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import joblib

from src.data.data_loader import generate_synthetic_telco_data, load_telco_data
from src.data.feature_engineering import engineer_features
from src.data.preprocessing import preprocess_pipeline
from src.analysis.segmentation import segment_customers
from src.models.train_model import train_and_save_best
from src.models.predict import predict_batch
from src.utils.config import settings

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Intelligence System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .block-container {padding-top: 1rem; padding-bottom: 1rem;}
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #667eea22 0%, #764ba222 100%);
        border-radius: 10px; padding: 12px 16px;
    }
    [data-testid="stMetricLabel"] {font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Data loading & caching ───────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading and preparing data...")
def load_data():
    """Load raw data, engineer features, segment, preprocess, train model."""
    csv_path = settings.raw_dir / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    if csv_path.exists():
        raw_df = load_telco_data(csv_path)
    else:
        st.info("Telco CSV not found — using synthetic data for demo.")
        raw_df = generate_synthetic_telco_data()

    featured_df = engineer_features(raw_df)

    seg_df, _, _, seg_descriptions = segment_customers(featured_df)

    processed_df, scaler = preprocess_pipeline(seg_df)

    non_feature_cols = ["tenure_group", "segment", "segment_label"]
    train_df = processed_df.drop(
        columns=[c for c in non_feature_cols if c in processed_df.columns],
        errors="ignore",
    )

    model_path = settings.model_dir / "xgboost_churn.joblib"
    if model_path.exists():
        model = joblib.load(model_path)
        feature_cols = [c for c in train_df.columns if c != "Churn"]
    else:
        model, model_name, metrics = train_and_save_best(train_df)
        feature_cols = [c for c in train_df.columns if c != "Churn"]

    pred_df = predict_batch(model, train_df, feature_cols)

    display_df = seg_df.copy()
    display_df["churn_probability"] = pred_df["churn_probability"].values
    display_df["churn_prediction"] = pred_df["churn_prediction"].values

    return display_df, model, feature_cols, seg_descriptions


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    st.title("📊 AI-Powered Customer Intelligence System")
    st.markdown("*Hybrid Analytical RAG for Churn Prediction & Sales Insights*")

    df, model, feature_cols, seg_desc = load_data()

    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "Sales Analytics",
            "Customer Segmentation",
            "Churn Prediction",
            "AI Business Assistant",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Dataset:** {len(df):,} customers")
    st.sidebar.markdown(f"**Churn rate:** {df['Churn'].mean() * 100:.1f}%")

    if page == "Sales Analytics":
        from app.components.sales_dashboard import render as render_sales
        render_sales(df)

    elif page == "Customer Segmentation":
        from app.components.churn_dashboard import render_segmentation
        render_segmentation(df)

        st.subheader("Segment Descriptions")
        for desc in seg_desc:
            st.markdown(f"- {desc}")

    elif page == "Churn Prediction":
        from app.components.churn_dashboard import render_churn_overview, render_prediction_form
        render_churn_overview(df)
        st.markdown("---")
        render_prediction_form(model, feature_cols)

    elif page == "AI Business Assistant":
        from app.components.ai_assistant import render as render_assistant
        render_assistant(df, model)


if __name__ == "__main__":
    main()
