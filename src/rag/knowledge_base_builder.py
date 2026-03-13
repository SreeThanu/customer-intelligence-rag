"""Build a domain knowledge base of text documents for the RAG pipeline.

Documents cover EDA insights, churn research, and retention strategies so the
LLM can ground its answers in factual business context.
"""

from pathlib import Path
from typing import Dict, List

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

KNOWLEDGE_DOCS: List[Dict[str, str]] = [
    {
        "id": "eda_overview",
        "title": "EDA Overview — Telco Customer Churn",
        "content": (
            "The Telco Customer Churn dataset contains approximately 7,043 customer records. "
            "The overall churn rate is roughly 26.5%. Customers on month-to-month contracts "
            "exhibit churn rates exceeding 42%, while those on two-year contracts churn at "
            "less than 3%. Fiber-optic internet users churn at about 42%, significantly higher "
            "than DSL users (~19%). Average tenure for churned customers is 18 months compared "
            "to 38 months for retained ones. Senior citizens represent 16% of the base but "
            "account for a disproportionate share of churn."
        ),
    },
    {
        "id": "churn_drivers",
        "title": "Key Churn Drivers — Research Findings",
        "content": (
            "Research identifies contract type, tenure, monthly charges, and internet service "
            "type as the strongest predictors of churn. Customers paying via electronic check "
            "churn at higher rates, potentially due to the manual nature of the process. "
            "Lack of add-on services (online security, tech support, online backup) correlates "
            "with higher churn. Paperless billing customers churn more, which may reflect "
            "lower engagement with company communications."
        ),
    },
    {
        "id": "retention_strategies",
        "title": "Customer Retention Strategies",
        "content": (
            "Effective retention tactics include: 1) Offering discounted annual or two-year "
            "contracts to month-to-month customers; 2) Bundling add-on services (security, "
            "backup, tech support) at reduced prices; 3) Proactive outreach to customers "
            "within their first 12 months; 4) Dedicated support for fiber-optic customers "
            "to resolve service quality concerns; 5) Automatic payment incentives to move "
            "customers off electronic check; 6) Loyalty programs rewarding tenure milestones."
        ),
    },
    {
        "id": "segmentation_insights",
        "title": "Customer Segmentation Insights",
        "content": (
            "KMeans clustering reveals four primary segments: 1) High-value loyalists — "
            "long tenure, high spend, multiple services, lowest churn risk; 2) New high-spend — "
            "short tenure with high monthly charges, highest early-churn risk; 3) Budget-stable — "
            "low monthly spend, moderate tenure, price-sensitive but unlikely to churn; "
            "4) At-risk — medium tenure with declining engagement metrics, responds well to "
            "proactive retention campaigns."
        ),
    },
    {
        "id": "revenue_analysis",
        "title": "Revenue & Sales Analysis",
        "content": (
            "Monthly revenue distribution shows a bimodal pattern with peaks around $20 and $80. "
            "The top 25% of customers by MonthlyCharges contribute over 50% of total revenue. "
            "Fiber-optic customers generate the highest per-customer revenue but also the highest "
            "churn cost. Contract upgrades from month-to-month to annual plans reduce churn by "
            "~60% while increasing customer lifetime value by an estimated 2.5x."
        ),
    },
    {
        "id": "model_performance",
        "title": "ML Model Performance Summary",
        "content": (
            "XGBoost typically outperforms RandomForest on this dataset with ROC-AUC of 0.84 vs "
            "0.82. Both models identify Contract type, tenure, MonthlyCharges, TotalCharges, "
            "and InternetService as the top 5 features. Precision-recall trade-off analysis "
            "suggests using a probability threshold of 0.35 instead of 0.5 to capture more "
            "true churners at the cost of slightly more false positives — a worthwhile trade-off "
            "given the high cost of customer acquisition."
        ),
    },
    {
        "id": "industry_benchmarks",
        "title": "Telecom Industry Churn Benchmarks",
        "content": (
            "Average telecom industry churn rate ranges from 1.5% to 3% monthly (18-36% annually). "
            "Customer acquisition cost in telecom is 5-7x higher than retention cost. "
            "A 5% improvement in retention can increase profits by 25-95%. "
            "Top-performing carriers maintain annual churn below 15% through bundling strategies, "
            "loyalty rewards, and proactive at-risk customer identification using ML models."
        ),
    },
]


def get_documents() -> List[Dict[str, str]]:
    """Return the full list of knowledge base documents."""
    return KNOWLEDGE_DOCS


def get_document_texts() -> List[str]:
    """Return plain-text content suitable for embedding."""
    return [f"{doc['title']}\n\n{doc['content']}" for doc in KNOWLEDGE_DOCS]


def get_document_ids() -> List[str]:
    return [doc["id"] for doc in KNOWLEDGE_DOCS]


def save_documents_to_disk(output_dir: Path | None = None) -> Path:
    """Write each document as a .txt file for inspection or alternative ingestion."""
    if output_dir is None:
        output_dir = settings.vector_dir / "documents"
    output_dir.mkdir(parents=True, exist_ok=True)

    for doc in KNOWLEDGE_DOCS:
        path = output_dir / f"{doc['id']}.txt"
        path.write_text(f"{doc['title']}\n\n{doc['content']}")

    logger.info("Saved %d documents to %s", len(KNOWLEDGE_DOCS), output_dir)
    return output_dir
