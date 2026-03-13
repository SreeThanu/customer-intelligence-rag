"""Retriever — combines embedding search with document lookup."""

from typing import Dict, List

from src.rag.embedding_generator import embed_query
from src.rag.knowledge_base_builder import get_documents
from src.rag.vector_store import FAISSVectorStore
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DocumentRetriever:
    """Retrieve relevant knowledge-base documents for a user query."""

    def __init__(self, store: FAISSVectorStore):
        self.store = store
        self._doc_map: Dict[str, Dict[str, str]] = {
            doc["id"]: doc for doc in get_documents()
        }

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, str]]:
        """Embed the query, search the vector store, return full documents.

        Returns:
            List of dicts with ``id``, ``title``, ``content``, and ``score``.
        """
        query_vec = embed_query(query)
        hits = self.store.search(query_vec, top_k=top_k)

        results = []
        for hit in hits:
            doc = self._doc_map.get(hit["doc_id"], {})
            results.append(
                {
                    "id": hit["doc_id"],
                    "title": doc.get("title", ""),
                    "content": doc.get("content", ""),
                    "score": hit["score"],
                }
            )
        logger.info("Retrieved %d documents for query: '%s'", len(results), query[:80])
        return results

    def retrieve_as_context(self, query: str, top_k: int = 3) -> str:
        """Return a single string suitable for insertion into an LLM prompt."""
        docs = self.retrieve(query, top_k=top_k)
        parts = []
        for i, doc in enumerate(docs, 1):
            parts.append(f"[Source {i}: {doc['title']}]\n{doc['content']}")
        return "\n\n".join(parts)
