"""
CineRAG — Semantic Retrieval (Qdrant Dense Vector Search)
Embeds the query and searches Qdrant for the top-N most similar film chunks.
"""

from __future__ import annotations
import time
from loguru import logger
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import ScoredPoint

from src.config import get_settings


class SemanticRetriever:
    """
    Singleton-friendly semantic retriever.
    Loads the embedding model once and reuses it across queries.
    """

    def __init__(self, model: SentenceTransformer, client: QdrantClient):
        self.model   = model
        self.client  = client
        self.settings = get_settings()

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        """
        Embed the query, search Qdrant, and return a list of result dicts.

        Returns:
            List of dicts: {chunk_id, film_id, score, metadata, text}
        """
        k = top_k or self.settings.semantic_top_k
        t0 = time.perf_counter()

        # Encode query
        query_vector = self.model.encode(
            query,
            normalize_embeddings=True,
        ).tolist()

        # Search Qdrant
        hits: list[ScoredPoint] = self.client.search(
            collection_name=self.settings.qdrant_collection,
            query_vector=query_vector,
            limit=k,
            with_payload=True,
            score_threshold=0.0,
        )

        elapsed = (time.perf_counter() - t0) * 1000
        logger.debug(f"Semantic search: {len(hits)} results in {elapsed:.1f}ms")

        return [
            {
                "chunk_id": hit.payload.get("chunk_id", ""),
                "film_id":  hit.payload.get("film_id"),
                "score":    hit.score,
                "metadata": {k: v for k, v in hit.payload.items() if k not in ("text", "chunk_id", "parent_id", "chunk_type")},
                "text":     hit.payload.get("text", ""),
                "source":   "semantic",
            }
            for hit in hits
        ]
