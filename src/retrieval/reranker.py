"""
CineRAG — Cross-Encoder Reranker
Uses BAAI/bge-reranker-base to rerank top-10 candidates → top-5.
"""

from __future__ import annotations
import time
from loguru import logger
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

from src.config import get_settings


class CrossEncoderReranker:
    """
    Cross-encoder reranker using BAAI/bge-reranker-base.
    Scores (query, document) pairs and returns top-k results.
    """

    def __init__(self):
        self.settings = get_settings()
        self.model    = None
        self.tokenizer = None
        self.device   = "cuda" if torch.cuda.is_available() else "cpu"
        self._load()

    def _load(self) -> None:
        logger.info(f"Loading reranker: {self.settings.reranker_model} on {self.device}")
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.settings.reranker_model)
        self.model     = AutoModelForSequenceClassification.from_pretrained(
            self.settings.reranker_model
        )
        self.model.to(self.device)
        self.model.eval()
        elapsed = (time.perf_counter() - t0) * 1000
        logger.success(f"Reranker loaded in {elapsed:.0f}ms")

    def rerank(self, query: str, candidates: list[dict], top_k: int | None = None) -> list[dict]:
        """
        Rerank candidates using cross-encoder scoring.

        Args:
            query:      The user query string
            candidates: List of result dicts (from RRF or semantic)
            top_k:      Number of top results to return

        Returns:
            Reranked list with rerank_score added, top_k items.
        """
        if not candidates:
            return []

        k = top_k or self.settings.reranker_top_k
        t0 = time.perf_counter()

        # Build (query, document) pairs for scoring
        pairs = [(query, c.get("text", "") or c.get("metadata", {}).get("overview", "")) for c in candidates]

        with torch.no_grad():
            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            logits = self.model(**inputs).logits
            scores = logits.squeeze(-1).float().cpu().tolist()

        # Normalise single scalar case
        if isinstance(scores, float):
            scores = [scores]

        # Attach scores and sort
        for result, score in zip(candidates, scores):
            result["rerank_score"] = float(score)

        reranked = sorted(candidates, key=lambda r: r["rerank_score"], reverse=True)[:k]

        elapsed = (time.perf_counter() - t0) * 1000
        logger.debug(f"Reranker: {len(candidates)} → {len(reranked)} in {elapsed:.1f}ms")
        return reranked
