"""FAISS-backed vector store for document retrieval."""

from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

INDEX_FILE = "faiss_index.bin"
IDS_FILE = "doc_ids.npy"


class FAISSVectorStore:
    """Thin wrapper around a FAISS flat-IP index with doc-id tracking."""

    def __init__(self, dimension: int | None = None):
        self.index: Optional[faiss.IndexFlatIP] = None
        self.doc_ids: List[str] = []
        self.dimension = dimension

    def create_index(
        self,
        embeddings: np.ndarray,
        doc_ids: List[str],
    ) -> None:
        """Build a new FAISS index from embeddings.

        Args:
            embeddings: 2-D float32 array, one row per document.
            doc_ids: Parallel list of document identifiers.
        """
        dim = embeddings.shape[1]
        self.dimension = dim
        self.index = faiss.IndexFlatIP(dim)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.doc_ids = list(doc_ids)
        logger.info("Created FAISS index with %d vectors (dim=%d)", len(doc_ids), dim)

    def search(
        self, query_embedding: np.ndarray, top_k: int = 3
    ) -> List[dict]:
        """Search the index and return top-k results.

        Returns:
            List of dicts with ``doc_id``, ``score``, and ``rank``.
        """
        if self.index is None:
            raise RuntimeError("Index not initialized — call create_index or load_index first")

        qe = query_embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(qe)
        scores, indices = self.index.search(qe, top_k)

        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx < 0:
                continue
            results.append(
                {"doc_id": self.doc_ids[idx], "score": float(score), "rank": rank + 1}
            )
        return results

    def save_index(self, directory: Path | None = None) -> None:
        """Persist the FAISS index and doc IDs to disk."""
        d = directory or settings.vector_dir
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / INDEX_FILE))
        np.save(str(d / IDS_FILE), np.array(self.doc_ids))
        logger.info("Index saved to %s", d)

    def load_index(self, directory: Path | None = None) -> None:
        """Load a previously saved index."""
        d = directory or settings.vector_dir
        self.index = faiss.read_index(str(d / INDEX_FILE))
        self.doc_ids = list(np.load(str(d / IDS_FILE), allow_pickle=True))
        self.dimension = self.index.d
        logger.info("Loaded FAISS index (%d vectors) from %s", self.index.ntotal, d)
