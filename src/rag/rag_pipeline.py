"""End-to-end RAG pipeline — retrieve context, augment prompt, generate answer."""

from typing import Any, Dict, Optional

from src.rag.embedding_generator import generate_embeddings
from src.rag.knowledge_base_builder import get_document_ids, get_document_texts
from src.rag.retriever import DocumentRetriever
from src.rag.vector_store import FAISSVectorStore
from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = (
    "You are an expert customer intelligence analyst for a telecom company. "
    "Use the provided context documents and any analytics data to give precise, "
    "actionable answers. Cite specific numbers when available. "
    "If you don't have enough information, say so clearly."
)


class RAGPipeline:
    """Orchestrates retrieval-augmented generation for business queries."""

    def __init__(self, llm_func: Optional[Any] = None):
        """
        Args:
            llm_func: Callable ``(system_prompt, user_message) -> str``.
                      If None, a simple echo/template response is returned.
        """
        self.store = FAISSVectorStore()
        self.retriever: Optional[DocumentRetriever] = None
        self.llm_func = llm_func
        self._initialized = False

    def initialize(self) -> None:
        """Build (or load) the vector index and prepare the retriever."""
        index_path = settings.vector_dir / "faiss_index.bin"
        if index_path.exists():
            self.store.load_index()
            logger.info("Loaded existing vector index")
        else:
            texts = get_document_texts()
            ids = get_document_ids()
            embeddings = generate_embeddings(texts)
            self.store.create_index(embeddings, ids)
            self.store.save_index()
            logger.info("Built and saved new vector index")

        self.retriever = DocumentRetriever(self.store)
        self._initialized = True

    def query(
        self,
        user_query: str,
        analytics_context: str = "",
        top_k: int = 3,
    ) -> Dict[str, str]:
        """Run a full RAG query.

        Args:
            user_query: Natural-language question from the user.
            analytics_context: Optional pre-computed analytics data to include.
            top_k: Number of documents to retrieve.

        Returns:
            Dict with ``answer``, ``sources``, and ``context``.
        """
        if not self._initialized:
            self.initialize()

        rag_context = self.retriever.retrieve_as_context(user_query, top_k=top_k)

        full_context = rag_context
        if analytics_context:
            full_context = f"--- Analytics Data ---\n{analytics_context}\n\n--- Knowledge Base ---\n{rag_context}"

        augmented_prompt = (
            f"Context:\n{full_context}\n\n"
            f"Question: {user_query}\n\n"
            "Provide a detailed, data-driven answer based on the context above."
        )

        if self.llm_func is not None:
            answer = self.llm_func(SYSTEM_PROMPT, augmented_prompt)
        else:
            answer = self._template_answer(user_query, full_context)

        sources = [
            doc["title"]
            for doc in self.retriever.retrieve(user_query, top_k=top_k)
        ]

        return {"answer": answer, "sources": sources, "context": full_context}

    @staticmethod
    def _template_answer(query: str, context: str) -> str:
        """Fallback when no LLM is configured — returns context with framing."""
        return (
            f"Based on available knowledge base and analytics:\n\n"
            f"{context}\n\n"
            f"(Note: Connect an LLM via OPENAI_API_KEY or Ollama for richer AI-generated answers.)"
        )
