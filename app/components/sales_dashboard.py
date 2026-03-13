"""Streamlit component — Sales Analytics Panel."""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import pandas as pd

from src.analytics.sales_analysis import (
    customer_value_analysis,
    revenue_distribution,
    top_revenue_segments,
)


def render(df: pd.DataFrame) -> None:
    """Render the sales analytics panel."""
    st.header("Sales & Revenue Analytics")

    rev = revenue_distribution(df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Monthly Revenue", f"${rev['total_monthly_revenue']:,.0f}")
    c2.metric("Avg Monthly Charge", f"${rev['mean']:.2f}")
    c3.metric("Median Charge", f"${rev['median']:.2f}")
    c4.metric("Customer Count", f"{len(df):,}")

    st.subheader("Monthly Charges Distribution")
    fig_hist = px.histogram(
        df,
        x="MonthlyCharges",
        nbins=40,
        color_discrete_sequence=["#636EFA"],
        title="Distribution of Monthly Charges",
    )
    fig_hist.update_layout(xaxis_title="Monthly Charges ($)", yaxis_title="Count")
    st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Customer Value Tiers")
    value_df = customer_value_analysis(df)
    st.dataframe(value_df, use_container_width=True)

    fig_tier = px.bar(
        value_df.reset_index(),
        x="value_tier",
        y="total_revenue",
        color="churn_rate",
        color_continuous_scale="RdYlGn_r",
        title="Revenue by Value Tier (colored by churn rate %)",
    )
    st.plotly_chart(fig_tier, use_container_width=True)

    if "segment_label" in df.columns:
        st.subheader("Top Revenue Segments")
        top_seg = top_revenue_segments(df)
        if not top_seg.empty:
            st.dataframe(top_seg, use_container_width=True)

    st.subheader("Revenue by Contract Type")
    if "Contract" in df.columns:
        contract_rev = (
            df.groupby("Contract")
            .agg(total_revenue=("TotalCharges", "sum"), customers=("Churn", "count"))
            .reset_index()
        )
        fig_contract = px.pie(
            contract_rev,
            names="Contract",
            values="total_revenue",
            title="Total Revenue Share by Contract Type",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        st.plotly_chart(fig_contract, use_container_width=True)
