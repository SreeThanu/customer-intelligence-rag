"""Intelligent query router — dispatches user queries to the appropriate backend."""

import re
from enum import Enum
from typing import List, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)


class QueryType(str, Enum):
    ML_PREDICTION = "ml_prediction"
    ANALYTICS = "analytics"
    RAG_KNOWLEDGE = "rag_knowledge"
    HYBRID = "hybrid"


PREDICTION_PATTERNS: List[re.Pattern] = [
    re.compile(r"predict\s+(churn|if|whether)", re.I),
    re.compile(r"churn\s+(probability|score|risk)\s+(for|of)", re.I),
    re.compile(r"will\s+(this|the)\s+customer\s+(churn|leave)", re.I),
    re.compile(r"likelihood\s+of\s+churn", re.I),
    re.compile(r"classify\s+customer", re.I),
]

ANALYTICS_PATTERNS: List[re.Pattern] = [
    re.compile(r"(churn|retention)\s+rate", re.I),
    re.compile(r"revenue\s+(distribution|trend|breakdown)", re.I),
    re.compile(r"(top|best|worst|highest|lowest)\s+(customer|segment|revenue)", re.I),
    re.compile(r"how\s+many\s+customers", re.I),
    re.compile(r"average\s+(spend|charge|tenure|revenue)", re.I),
    re.compile(r"customer\s+(distribution|count|breakdown)", re.I),
    re.compile(r"segment\s+(analysis|breakdown|comparison)", re.I),
    re.compile(r"high.risk\s+customers", re.I),
]

RAG_PATTERNS: List[re.Pattern] = [
    re.compile(r"why\s+(are|do)\s+customers\s+(leav|churn)", re.I),
    re.compile(r"(retention|reduce\s+churn)\s+strateg", re.I),
    re.compile(r"what\s+(drives|causes|factors|leads)", re.I),
    re.compile(r"recommend(ation)?s?\s+(to|for)", re.I),
    re.compile(r"industry\s+(benchmark|standard|average)", re.I),
    re.compile(r"best\s+practice", re.I),
    re.compile(r"explain\s+(churn|model|feature)", re.I),
]


def _match_score(query: str, patterns: List[re.Pattern]) -> int:
    return sum(1 for p in patterns if p.search(query))


def route_query(query: str) -> Tuple[QueryType, str]:
    """Classify a user query and return the route plus reasoning.

    Returns:
        (QueryType, explanation_string)
    """
    scores = {
        QueryType.ML_PREDICTION: _match_score(query, PREDICTION_PATTERNS),
        QueryType.ANALYTICS: _match_score(query, ANALYTICS_PATTERNS),
        QueryType.RAG_KNOWLEDGE: _match_score(query, RAG_PATTERNS),
    }

    ml = scores[QueryType.ML_PREDICTION]
    an = scores[QueryType.ANALYTICS]
    rag = scores[QueryType.RAG_KNOWLEDGE]

    if ml > 0 and (an > 0 or rag > 0):
        route = QueryType.HYBRID
        reason = "Query involves both prediction and contextual reasoning"
    elif an > 0 and rag > 0:
        route = QueryType.HYBRID
        reason = "Query needs both analytics data and knowledge base context"
    elif ml > 0:
        route = QueryType.ML_PREDICTION
        reason = "Query requests a churn prediction or classification"
    elif an > 0:
        route = QueryType.ANALYTICS
        reason = "Query asks for data metrics or statistical summaries"
    elif rag > 0:
        route = QueryType.RAG_KNOWLEDGE
        reason = "Query seeks explanations, strategies, or domain knowledge"
    else:
        route = QueryType.HYBRID
        reason = "No strong pattern match — using hybrid approach for best coverage"

    logger.info("Routed query to %s: %s", route.value, reason)
    return route, reason
