"""Generate vector embeddings using sentence-transformers."""

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_model_cache: dict = {}


def get_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Load (and cache) a SentenceTransformer model."""
    name = model_name or settings.embedding_model
    if name not in _model_cache:
        logger.info("Loading embedding model: %s", name)
        _model_cache[name] = SentenceTransformer(name)
    return _model_cache[name]


def generate_embeddings(
    texts: List[str],
    model_name: str | None = None,
    batch_size: int = 32,
    normalize: bool = True,
) -> np.ndarray:
    """Convert a list of text strings into dense vector embeddings.

    Args:
        texts: Documents or queries to embed.
        model_name: Override for the embedding model.
        batch_size: Encoding batch size.
        normalize: L2-normalize vectors for cosine similarity.

    Returns:
        2-D numpy array of shape ``(len(texts), embedding_dim)``.
    """
    model = get_embedding_model(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=normalize,
    )
    logger.info("Generated %d embeddings (dim=%d)", len(texts), embeddings.shape[1])
    return np.asarray(embeddings, dtype=np.float32)


def embed_query(query: str, model_name: str | None = None) -> np.ndarray:
    """Embed a single query string — convenience wrapper."""
    return generate_embeddings([query], model_name=model_name)[0]
