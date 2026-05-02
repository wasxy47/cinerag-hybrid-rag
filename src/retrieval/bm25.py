"""
CineRAG — BM25 Retrieval
Loads the pre-built BM25Okapi index from disk and performs keyword search.
"""

from __future__ import annotations
import pickle
import time
from pathlib import Path
from loguru import logger
from rank_bm25 import BM25Okapi

from src.config import get_settings

DATA_DIR  = Path(__file__).parent.parent.parent / "data"
BM25_FILE = DATA_DIR / "bm25_index.pkl"


class BM25Retriever:
    """
    BM25 keyword retriever backed by a pre-built rank_bm25 index.
    The index is loaded once at startup and kept in memory.
    """

    def __init__(self):
        self.settings   = get_settings()
        self.bm25:      BM25Okapi | None = None
        self.chunk_ids: list[str]  = []
        self.film_ids:  list[int]  = []
        self.texts:     list[str]  = []
        self.metadata:  list[dict] = []
        self._load()

    def _load(self) -> None:
        if not BM25_FILE.exists():
            raise FileNotFoundError(
                f"BM25 index not found at {BM25_FILE}. "
                "Run `python -m src.ingestion.ingest` first."
            )
        logger.info(f"Loading BM25 index from {BM25_FILE}...")
        t0 = time.perf_counter()
        with open(BM25_FILE, "rb") as f:
            payload = pickle.load(f)
        self.bm25       = payload["bm25"]
        self.chunk_ids  = payload["chunk_ids"]
        self.film_ids   = payload["film_ids"]
        self.texts      = payload["texts"]
        self.metadata   = payload["metadata"]
        elapsed = (time.perf_counter() - t0) * 1000
        logger.success(f"BM25 index loaded: {len(self.chunk_ids)} documents in {elapsed:.1f}ms")

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        """
        BM25 search over the indexed corpus.

        Returns:
            List of dicts: {chunk_id, film_id, score, metadata, text, source}
        """
        if self.bm25 is None:
            raise RuntimeError("BM25 index not loaded")

        k = top_k or self.settings.bm25_top_k
        t0 = time.perf_counter()

        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices by score
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:k]

        elapsed = (time.perf_counter() - t0) * 1000
        logger.debug(f"BM25 search: {len(top_indices)} results in {elapsed:.1f}ms")

        return [
            {
                "chunk_id": self.chunk_ids[i],
                "film_id":  self.film_ids[i],
                "score":    float(scores[i]),
                "metadata": self.metadata[i],
                "text":     self.texts[i],
                "source":   "bm25",
            }
            for i in top_indices
            if scores[i] > 0  # Skip zero-score results
        ]
