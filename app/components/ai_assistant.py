"""Streamlit component — Conversational AI Assistant powered by RAG."""

from typing import Optional

import streamlit as st
import pandas as pd

from src.analytics.churn_analysis import generate_churn_summary
from src.analytics.sales_analysis import generate_sales_summary
from src.query_router.router import QueryType, route_query
from src.rag.rag_pipeline import RAGPipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _get_pipeline() -> RAGPipeline:
    """Get or create a cached RAG pipeline."""
    if "rag_pipeline" not in st.session_state:
        pipeline = RAGPipeline()
        pipeline.initialize()
        st.session_state.rag_pipeline = pipeline
    return st.session_state.rag_pipeline


def render(df: pd.DataFrame, model=None) -> None:
    """Render the AI assistant chat interface."""
    st.header("AI Business Assistant")
    st.caption("Ask questions about customer churn, retention strategies, revenue insights, or request predictions.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    example_queries = [
        "Why are customers leaving?",
        "What is the overall churn rate?",
        "What retention strategies should we use?",
        "Which customer segments generate the most revenue?",
        "What are the key drivers of churn?",
    ]
    with st.expander("Example queries"):
        for q in example_queries:
            if st.button(q, key=f"example_{q}"):
                _handle_query(q, df, model)
                st.rerun()

    user_input = st.chat_input("Ask me anything about your customers...")
    if user_input:
        _handle_query(user_input, df, model)
        st.rerun()


def _handle_query(query: str, df: pd.DataFrame, model=None) -> None:
    """Route, process, and respond to a user query."""
    st.session_state.chat_history.append({"role": "user", "content": query})

    route, reason = route_query(query)
    logger.info("Route: %s — %s", route.value, reason)

    analytics_context = ""

    if route in (QueryType.ANALYTICS, QueryType.HYBRID):
        churn_ctx = generate_churn_summary(df)
        sales_ctx = generate_sales_summary(df)
        analytics_context = f"{churn_ctx}\n\n{sales_ctx}"

    pipeline = _get_pipeline()
    result = pipeline.query(query, analytics_context=analytics_context)

    response_parts = []
    response_parts.append(result["answer"])

    if result.get("sources"):
        response_parts.append("\n\n**Sources:** " + ", ".join(result["sources"]))

    response_parts.append(f"\n\n*Routed via: {route.value} — {reason}*")

    full_response = "\n".join(response_parts)
    st.session_state.chat_history.append({"role": "assistant", "content": full_response})
