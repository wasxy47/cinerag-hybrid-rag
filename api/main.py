"""
CineRAG — FastAPI Application
Endpoints: /health, /search, /benchmark
All models are initialised once at startup and shared across requests.
"""

from __future__ import annotations
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from src.config import get_settings
from src.models import (
    SearchRequest, SearchResponse,
    HealthResponse, BenchmarkResponse, BenchmarkResult,
)
from src.retrieval.semantic import SemanticRetriever
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.reranker import CrossEncoderReranker
from src.pipeline.rag import RAGPipeline

load_dotenv()

DATA_DIR       = Path(__file__).parent.parent / "data"
BENCHMARK_FILE = DATA_DIR / "benchmark_results.json"

# ── App-wide singletons ───────────────────────────────────────────────────
_pipeline: RAGPipeline | None = None
_qdrant:   QdrantClient | None = None
_settings  = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all models once at startup."""
    global _pipeline, _qdrant, _settings
    _settings = get_settings()

    logger.info("🚀 CineRAG starting up...")

    # Connect to Qdrant
    logger.info(f"Connecting to Qdrant @ {_settings.qdrant_url}")
    _qdrant = QdrantClient(host=_settings.qdrant_host, port=_settings.qdrant_port)

    # Load embedding model
    logger.info(f"Loading embedding model: {_settings.embedding_model}")
    embedding_model = SentenceTransformer(_settings.embedding_model)

    # Initialise retrievers
    semantic_retriever = SemanticRetriever(model=embedding_model, client=_qdrant)
    bm25_retriever     = BM25Retriever()
    reranker           = CrossEncoderReranker()

    # Build pipeline
    _pipeline = RAGPipeline(
        semantic_retriever=semantic_retriever,
        bm25_retriever=bm25_retriever,
        reranker=reranker,
    )

    logger.info("✅ CineRAG is ready!")
    yield

    # Cleanup
    logger.info("CineRAG shutting down...")


# ── FastAPI App ───────────────────────────────────────────────────────────

app = FastAPI(
    title="CineRAG API",
    description=(
        "Intelligent film discovery engine using hybrid RAG retrieval.\n\n"
        "Combines semantic search, BM25, RRF fusion, cross-encoder reranking, "
        "and Groq LLM to answer natural-language film queries with sourced recommendations."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow frontend on any origin in dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Middleware: request timing ────────────────────────────────────────────

@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{ms:.1f}"
    return response


# ── Routes ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Check service health, Qdrant connection, and model readiness."""
    qdrant_ok   = False
    film_count  = None
    models_ok   = _pipeline is not None

    try:
        if _qdrant and _settings:
            info = _qdrant.get_collection(_settings.qdrant_collection)
            qdrant_ok  = True
            film_count = info.points_count
    except Exception as e:
        logger.warning(f"Qdrant health check failed: {e}")

    status = "ok" if (qdrant_ok and models_ok) else ("degraded" if models_ok else "down")

    return HealthResponse(
        status        = status,
        qdrant        = qdrant_ok,
        models_loaded = models_ok,
        film_count    = film_count,
    )


@app.post("/search", response_model=SearchResponse, tags=["Search"])
async def search(request: SearchRequest):
    """
    Main search endpoint.

    Submit a natural-language film query and receive recommendations
    backed by hybrid retrieval (semantic + BM25 + reranking) and Groq LLM.
    """
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised. Try again shortly.")

    try:
        result = _pipeline.search(request)
        return result
    except Exception as e:
        logger.opt(exception=True).error("Search error: {}", str(e))
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.get("/benchmark", response_model=BenchmarkResponse, tags=["Evaluation"])
async def benchmark():
    """
    Return RAGAS benchmark results comparing naive vs semantic vs hybrid+reranker.
    Results are pre-computed by running `python -m src.evaluation.evaluate`.
    """
    if not BENCHMARK_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Benchmark results not found. Run `python -m src.evaluation.evaluate` first.",
        )
    with open(BENCHMARK_FILE, "r") as f:
        data = json.load(f)
    return BenchmarkResponse(**data)


@app.get("/", tags=["System"])
async def root():
    return {
        "service":     "CineRAG",
        "version":     "1.0.0",
        "description": "Hybrid RAG film discovery engine",
        "docs":        "/docs",
        "health":      "/health",
        "search":      "POST /search",
        "benchmark":   "/benchmark",
    }
