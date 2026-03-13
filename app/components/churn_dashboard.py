"""Streamlit component — Churn Prediction & Segmentation Panel."""

from typing import Any, List

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import pandas as pd

from src.analytics.churn_analysis import churn_by_contract, churn_rate, high_risk_customers
from src.models.predict import predict_single


def render_churn_overview(df: pd.DataFrame) -> None:
    """Display churn KPIs and breakdown charts."""
    st.header("Churn Analytics")

    cr = churn_rate(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall Churn Rate", f"{cr['churn_rate_pct']:.1f}%")
    c2.metric("Customers Churned", f"{cr['churned']:,}")
    c3.metric("Customers Retained", f"{cr['retained']:,}")

    col_left, col_right = st.columns(2)

    with col_left:
        churn_counts = df["Churn"].value_counts().reset_index()
        churn_counts.columns = ["Churn", "Count"]
        churn_counts["Label"] = churn_counts["Churn"].map({0: "Retained", 1: "Churned"})
        fig = px.pie(
            churn_counts,
            names="Label",
            values="Count",
            color="Label",
            color_discrete_map={"Retained": "#2ecc71", "Churned": "#e74c3c"},
            title="Churn Distribution",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        if "Contract" in df.columns:
            by_contract = churn_by_contract(df).reset_index()
            fig2 = px.bar(
                by_contract,
                x="Contract",
                y="churn_rate_pct",
                color="churn_rate_pct",
                color_continuous_scale="RdYlGn_r",
                title="Churn Rate by Contract Type",
            )
            fig2.update_layout(yaxis_title="Churn Rate (%)")
            st.plotly_chart(fig2, use_container_width=True)

    if "churn_probability" in df.columns:
        st.subheader("High-Risk Customers")
        threshold = st.slider("Risk threshold", 0.5, 1.0, 0.7, 0.05)
        risky = high_risk_customers(df, threshold=threshold)
        if not risky.empty:
            display_cols = [
                c for c in ["tenure", "MonthlyCharges", "Contract", "InternetService",
                            "churn_probability", "segment_label"]
                if c in risky.columns
            ]
            st.dataframe(risky[display_cols], use_container_width=True)
        else:
            st.info("No customers above the selected threshold.")


def render_segmentation(df: pd.DataFrame) -> None:
    """Visualize customer segments."""
    st.header("Customer Segmentation")

    if "segment_label" not in df.columns:
        st.warning("Run segmentation first to see clusters.")
        return

    fig = px.scatter(
        df,
        x="tenure",
        y="MonthlyCharges",
        color="segment_label",
        size="TotalCharges",
        hover_data=["Churn"],
        title="Customer Segments (tenure vs. Monthly Charges)",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    st.plotly_chart(fig, use_container_width=True)

    seg_summary = (
        df.groupby("segment_label")
        .agg(
            count=("Churn", "count"),
            avg_tenure=("tenure", "mean"),
            avg_monthly=("MonthlyCharges", "mean"),
            churn_rate=("Churn", "mean"),
        )
        .round(2)
    )
    seg_summary["churn_rate"] = (seg_summary["churn_rate"] * 100).round(1)
    st.dataframe(seg_summary, use_container_width=True)


def render_prediction_form(
    model: Any, feature_columns: List[str]
) -> None:
    """Interactive form to predict churn for a single customer."""
    st.header("Predict Churn for a Customer")

    with st.form("churn_prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            tenure = st.number_input("Tenure (months)", 0, 72, 12)
            monthly = st.number_input("Monthly Charges ($)", 18.0, 120.0, 50.0, step=5.0)
            total = st.number_input("Total Charges ($)", 0.0, 9000.0, float(tenure * monthly), step=100.0)
        with col2:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            payment = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
        with col3:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        submitted = st.form_submit_button("Predict Churn", type="primary")

    if submitted:
        raw_features = {
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "gender": 1 if gender == "Male" else 0,
            "SeniorCitizen": senior,
            "Partner": 1 if partner == "Yes" else 0,
            "Dependents": 1 if dependents == "Yes" else 0,
            "PhoneService": 1,
            "PaperlessBilling": 1,
            "Contract_One year": 1 if contract == "One year" else 0,
            "Contract_Two year": 1 if contract == "Two year" else 0,
            "InternetService_Fiber optic": 1 if internet == "Fiber optic" else 0,
            "InternetService_No": 1 if internet == "No" else 0,
            "PaymentMethod_Credit card (automatic)": 1 if payment == "Credit card (automatic)" else 0,
            "PaymentMethod_Electronic check": 1 if payment == "Electronic check" else 0,
            "PaymentMethod_Mailed check": 1 if payment == "Mailed check" else 0,
        }

        try:
            label, prob = predict_single(model, raw_features, feature_columns)
            if label == 1:
                st.error(f"**High churn risk** — probability: {prob:.1%}")
            else:
                st.success(f"**Low churn risk** — probability: {prob:.1%}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
