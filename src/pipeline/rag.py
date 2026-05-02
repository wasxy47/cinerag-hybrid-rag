"""
CineRAG — RAG Pipeline Orchestrator
Full pipeline: query → parallel retrieval → RRF → reranker → Groq LLM → response
All steps are traced with LangSmith @traceable decorators.
"""

from __future__ import annotations
import os
import asyncio
import time
from typing import Optional
from loguru import logger
from dotenv import load_dotenv

from langsmith import traceable
from groq import Groq

from src.config import get_settings
from src.models import SearchRequest, SearchResponse, FilmSource, RetrievalMode
from src.retrieval.semantic import SemanticRetriever
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker

load_dotenv()

SYSTEM_PROMPT = """You are CineRAG, a world-class film expert and recommendation AI.

Your role: Answer the user's film query using ONLY the film data provided in the context.
Do not invent films, directors, or facts that aren't in the context.

Response format:
1. A brief 2-3 sentence introduction directly addressing the query.
2. Numbered film recommendations (match the number of films in context).
   For each film:
   - **Title (Year)** — Director if known
   - Why it matches the query (1-2 sentences, specific and insightful)
   - A key detail: genre blend, tone, notable aspect

Be specific, enthusiastic, and knowledgeable. Avoid generic phrases like "great film" or "worth watching."
"""


def _result_to_source(result: dict) -> FilmSource:
    meta = result.get("metadata", {})
    return FilmSource(
        film_id      = meta.get("film_id", 0),
        title        = meta.get("title", "Unknown"),
        year         = meta.get("release_year", "N/A"),
        director     = meta.get("director"),
        genres       = meta.get("genres", []),
        vote_average = meta.get("vote_average"),
        poster_url   = meta.get("poster_url"),
        overview     = meta.get("overview", ""),
        relevance_score = result.get("rerank_score") or result.get("rrf_score") or result.get("score", 0.0),
    )


def _build_context(results: list[dict]) -> str:
    """Format top results into an LLM-readable context block."""
    lines = []
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        title    = meta.get("title", "Unknown")
        year     = meta.get("release_year", "N/A")
        director = meta.get("director", "Unknown")
        genres   = ", ".join(meta.get("genres", []))
        overview = meta.get("overview", "")
        cast     = ", ".join(meta.get("cast", [])[:4])
        rating   = meta.get("vote_average", "N/A")
        keywords = ", ".join(meta.get("keywords", [])[:6])

        lines.append(
            f"[Film {i}] {title} ({year})\n"
            f"  Director: {director} | Rating: {rating}/10\n"
            f"  Genres: {genres}\n"
            f"  Cast: {cast}\n"
            f"  Keywords: {keywords}\n"
            f"  Overview: {overview}\n"
        )
    return "\n".join(lines)


class RAGPipeline:
    """
    The full CineRAG pipeline with LangSmith tracing.
    Holds all models as singletons — initialised once at startup.
    """

    def __init__(
        self,
        semantic_retriever: SemanticRetriever,
        bm25_retriever: BM25Retriever,
        reranker: CrossEncoderReranker,
    ):
        self.semantic  = semantic_retriever
        self.bm25      = bm25_retriever
        self.reranker  = reranker
        self.settings  = get_settings()
        self.groq      = Groq(api_key=self.settings.groq_api_key)

        # Configure LangSmith tracing
        os.environ["LANGSMITH_API_KEY"]      = self.settings.langsmith_api_key
        os.environ["LANGSMITH_PROJECT"]      = self.settings.langsmith_project
        os.environ["LANGSMITH_TRACING_V2"]   = str(self.settings.langsmith_tracing_v2).lower()

        logger.info("RAG Pipeline initialised with LangSmith tracing")

    # ── Traced Steps ──────────────────────────────────────────────────────

    @traceable(name="semantic_retrieval", run_type="retriever")
    def _semantic_step(self, query: str, top_k: int) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        results = self.semantic.retrieve(query, top_k=top_k)
        return results, (time.perf_counter() - t0) * 1000

    @traceable(name="bm25_retrieval", run_type="retriever")
    def _bm25_step(self, query: str, top_k: int) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        results = self.bm25.retrieve(query, top_k=top_k)
        return results, (time.perf_counter() - t0) * 1000

    @traceable(name="rrf_fusion", run_type="chain")
    def _fusion_step(self, semantic_results: list[dict], bm25_results: list[dict]) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        fused = reciprocal_rank_fusion(semantic_results, bm25_results)
        return fused, (time.perf_counter() - t0) * 1000

    @traceable(name="cross_encoder_rerank", run_type="chain")
    def _rerank_step(self, query: str, candidates: list[dict]) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        reranked = self.reranker.rerank(query, candidates)
        return reranked, (time.perf_counter() - t0) * 1000

    @traceable(name="groq_llm_generation", run_type="llm")
    def _llm_step(self, query: str, context: str, top_k: int) -> tuple[str, int, float]:
        t0 = time.perf_counter()
        user_msg = (
            f"User query: {query}\n\n"
            f"Film context:\n{context}\n\n"
            f"Provide {top_k} film recommendations based on the context above."
        )
        response = self.groq.chat.completions.create(
            model=self.settings.llm_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            temperature=0.4,
            max_tokens=1200,
        )
        answer      = response.choices[0].message.content
        tokens_used = response.usage.total_tokens
        return answer, tokens_used, (time.perf_counter() - t0) * 1000

    # ── Main Search Entry Point ───────────────────────────────────────────

    @traceable(name="cinerag_search", run_type="chain")
    def search(self, request: SearchRequest) -> SearchResponse:
        total_start = time.perf_counter()
        latency: dict[str, float] = {}

        query  = request.query
        top_k  = request.top_k
        mode   = request.mode

        logger.info(f"Query: '{query}' | mode={mode} | top_k={top_k}")

        # ── Naive mode: semantic only, no reranker ────────────────────────
        if mode == "naive":
            sem_results, latency["semantic"] = self._semantic_step(query, top_k * 4)
            top_results = sem_results[:top_k]
            latency.update({"bm25": 0, "fusion": 0, "rerank": 0})

        # ── Semantic mode: semantic + Groq, no reranker ───────────────────
        elif mode == "semantic":
            sem_results, latency["semantic"] = self._semantic_step(query, top_k * 4)
            top_results = sem_results[:self.settings.fusion_top_k]
            latency.update({"bm25": 0, "fusion": 0, "rerank": 0})

        # ── Hybrid mode: semantic + BM25 + RRF + reranker (default) ──────
        else:
            # Run semantic and BM25 in parallel using threads
            sem_results, latency["semantic"] = self._semantic_step(
                query, self.settings.semantic_top_k
            )
            bm25_results, latency["bm25"] = self._bm25_step(
                query, self.settings.bm25_top_k
            )
            fused, latency["fusion"] = self._fusion_step(sem_results, bm25_results)
            top_results, latency["rerank"] = self._rerank_step(query, fused)

        # ── LLM Generation ────────────────────────────────────────────────
        context = _build_context(top_results[:top_k])
        answer, tokens_used, latency["llm"] = self._llm_step(query, context, top_k)

        latency["total"] = (time.perf_counter() - total_start) * 1000

        sources = [_result_to_source(r) for r in top_results[:top_k]]

        logger.info(
            f"Search complete: {len(sources)} sources | "
            f"total={latency['total']:.0f}ms | tokens={tokens_used}"
        )

        return SearchResponse(
            query       = query,
            mode        = mode,
            answer      = answer,
            sources     = sources,
            latency_ms  = {k: round(v, 1) for k, v in latency.items()},
            tokens_used = tokens_used,
        )
