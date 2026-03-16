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


def _build_segment_summary(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-segment statistics from filtered data."""
    filtered_df = filtered_df.copy()
    filtered_df["revenue"] = filtered_df["MonthlyCharges"] * filtered_df["tenure"]

    summary = (
        filtered_df.groupby("segment_label")
        .agg(
            count=("Churn", "count"),
            avg_tenure=("tenure", "mean"),
            avg_monthly=("MonthlyCharges", "mean"),
            churn_rate=("Churn", "mean"),
            total_revenue=("revenue", "sum"),
            avg_total_charges=("TotalCharges", "mean"),
        )
        .reset_index()
        .round(2)
    )
    summary["churn_rate_pct"] = (summary["churn_rate"] * 100).round(1)
    return summary


def _generate_segment_insights(summary: pd.DataFrame, total_customers: int) -> list:
    """Automatically produce human-readable segment insights."""
    insights = []

    highest_churn = summary.loc[summary["churn_rate_pct"].idxmax()]
    lowest_churn = summary.loc[summary["churn_rate_pct"].idxmin()]
    largest = summary.loc[summary["count"].idxmax()]
    top_revenue = summary.loc[summary["total_revenue"].idxmax()]

    insights.append(
        f"**{highest_churn['segment_label']}** has the highest churn risk at "
        f"{highest_churn['churn_rate_pct']:.1f}% — "
        f"proactive retention campaigns should target this group first."
    )
    insights.append(
        f"**{lowest_churn['segment_label']}** is the most stable segment with only "
        f"{lowest_churn['churn_rate_pct']:.1f}% churn — "
        f"focus on maintaining their satisfaction with loyalty programs."
    )
    insights.append(
        f"**{largest['segment_label']}** is the largest segment with "
        f"{int(largest['count']):,} customers "
        f"({largest['count'] / total_customers * 100:.1f}% of the base)."
    )
    insights.append(
        f"**{top_revenue['segment_label']}** generates the highest revenue at "
        f"${top_revenue['total_revenue']:,.0f} — "
        f"protecting this segment directly impacts the bottom line."
    )

    if highest_churn["segment_label"] == top_revenue["segment_label"]:
        insights.append(
            f"**Critical:** The highest-churn segment is also the top revenue contributor. "
            f"Losing these customers would have an outsized financial impact."
        )

    spread = summary["churn_rate_pct"].max() - summary["churn_rate_pct"].min()
    insights.append(
        f"Churn rates vary by {spread:.1f} percentage points across segments, "
        f"confirming that a one-size-fits-all retention strategy is insufficient."
    )

    return insights


def render_segmentation(df: pd.DataFrame, seg_descriptions: list | None = None) -> None:
    """Interactive customer segmentation analytics dashboard."""
    st.header("Customer Segmentation Analytics")

    if "segment_label" not in df.columns:
        st.warning("Run segmentation first to see clusters.")
        return

    # ── Sidebar: segment filter ──────────────────────────────────────────
    all_segments = sorted(df["segment_label"].unique())
    selected = st.sidebar.multiselect(
        "Filter Segments",
        options=all_segments,
        default=all_segments,
        key="seg_filter",
    )
    if not selected:
        st.info("Select at least one segment from the sidebar.")
        return

    filtered_df = df[df["segment_label"].isin(selected)].copy()
    summary = _build_segment_summary(filtered_df)

    # ── KPI Cards ────────────────────────────────────────────────────────
    largest_seg = summary.loc[summary["count"].idxmax(), "segment_label"]
    highest_churn_seg = summary.loc[summary["churn_rate_pct"].idxmax(), "segment_label"]
    highest_churn_val = summary["churn_rate_pct"].max()
    top_rev_seg = summary.loc[summary["total_revenue"].idxmax(), "segment_label"]
    top_rev_val = summary["total_revenue"].max()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Segments Shown", len(summary))
    k2.metric("Largest Segment", largest_seg)
    k3.metric("Highest Churn", f"{highest_churn_seg}", delta=f"{highest_churn_val:.1f}%", delta_color="inverse")
    k4.metric("Top Revenue", f"{top_rev_seg}", delta=f"${top_rev_val:,.0f}", delta_color="normal")

    st.markdown("---")

    # ── Bubble Map ───────────────────────────────────────────────────────
    st.subheader("Segment Bubble Map")
    fig_bubble = px.scatter(
        summary,
        x="avg_tenure",
        y="avg_monthly",
        size="count",
        color="segment_label",
        text="segment_label",
        size_max=60,
        color_discrete_sequence=px.colors.qualitative.Set2,
        title="Segments by Avg Tenure, Avg Monthly Charges & Customer Count",
    )
    fig_bubble.update_traces(textposition="top center")
    fig_bubble.update_layout(
        xaxis_title="Average Tenure (months)",
        yaxis_title="Average Monthly Charges ($)",
    )
    st.plotly_chart(fig_bubble, use_container_width=True)

    # ── Churn Risk + Revenue (side by side) ──────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Churn Risk by Segment")
        fig_churn = px.bar(
            summary.sort_values("churn_rate_pct", ascending=True),
            x="churn_rate_pct",
            y="segment_label",
            orientation="h",
            color="churn_rate_pct",
            color_continuous_scale="RdYlGn_r",
            title="Churn Rate by Segment",
        )
        fig_churn.update_layout(
            xaxis_title="Churn Rate (%)",
            yaxis_title="",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_churn, use_container_width=True)

    with col_right:
        st.subheader("Revenue Contribution")
        fig_rev = px.pie(
            summary,
            values="total_revenue",
            names="segment_label",
            title="Revenue Share by Segment",
            color_discrete_sequence=px.colors.qualitative.Set2,
            hole=0.35,
        )
        fig_rev.update_traces(textinfo="percent+label")
        st.plotly_chart(fig_rev, use_container_width=True)

    # ── Detailed scatter (original) ──────────────────────────────────────
    st.subheader("Individual Customer View")
    fig_scatter = px.scatter(
        filtered_df,
        x="tenure",
        y="MonthlyCharges",
        color="segment_label",
        size="TotalCharges",
        hover_data=["Churn"],
        title="All Customers (tenure vs Monthly Charges)",
        color_discrete_sequence=px.colors.qualitative.Set2,
        opacity=0.6,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Summary Table ────────────────────────────────────────────────────
    st.subheader("Segment Summary Table")
    display_summary = summary.rename(columns={
        "segment_label": "Segment",
        "count": "Customers",
        "avg_tenure": "Avg Tenure",
        "avg_monthly": "Avg Monthly ($)",
        "churn_rate_pct": "Churn Rate (%)",
        "total_revenue": "Total Revenue ($)",
        "avg_total_charges": "Avg Total Charges ($)",
    }).drop(columns=["churn_rate"])
    st.dataframe(display_summary, use_container_width=True, hide_index=True)

    # ── Segment Descriptions ─────────────────────────────────────────────
    if seg_descriptions:
        st.subheader("Segment Descriptions")
        for desc in seg_descriptions:
            st.markdown(f"- {desc}")

    # ── AI Insights Panel ────────────────────────────────────────────────
    st.subheader("AI Segment Insights")
    insights = _generate_segment_insights(summary, len(df))
    for insight in insights:
        st.info(insight)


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
