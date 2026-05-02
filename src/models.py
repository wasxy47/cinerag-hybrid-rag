"""
CineRAG — Pydantic Data Models
Request/response schemas and internal data structures.
"""

from __future__ import annotations
from typing import Optional, Literal
from pydantic import BaseModel, Field
import time


# ── Retrieval Config ───────────────────────────────────────────────────────

RetrievalMode = Literal["naive", "semantic", "hybrid"]


# ── Film Data Models ───────────────────────────────────────────────────────

class CastMember(BaseModel):
    name:      str
    character: str = ""


class FilmDocument(BaseModel):
    """Raw film document as loaded from raw_movies.json."""
    id:                  int
    title:               str
    original_title:      str = ""
    tagline:             str = ""
    overview:            str = ""
    genres:              list[str] = []
    keywords:            list[str] = []
    cast:                list[CastMember] = []
    director:            Optional[str] = None
    release_date:        str = ""
    runtime:             Optional[int] = None
    vote_average:        Optional[float] = None
    vote_count:          Optional[int] = None
    popularity:          Optional[float] = None
    budget:              Optional[int] = None
    revenue:             Optional[int] = None
    poster_path:         str = ""
    backdrop_path:       str = ""
    original_language:   str = ""
    production_countries: list[str] = []
    status:              str = ""
    spoken_languages:    list[str] = []


class FilmChunk(BaseModel):
    """
    A chunk of film data ready for embedding/indexing.
    Parent-child relationship: parent holds the full doc,
    children are field-level chunks referencing the parent.
    """
    chunk_id:    str   # e.g. "12345_overview"
    parent_id:   str   # film id, e.g. "12345"
    chunk_type:  Literal["parent", "overview", "cast", "keywords", "combined"]
    film_id:     int
    film_title:  str
    release_year: str
    text:        str   # The actual text to embed
    metadata:    dict  # Full film metadata for display


# ── API Request / Response Models ─────────────────────────────────────────

class SearchRequest(BaseModel):
    query:   str            = Field(..., min_length=3, max_length=500, description="Natural language film query")
    top_k:   int            = Field(5,  ge=1, le=20,  description="Number of film recommendations to return")
    mode:    RetrievalMode  = Field("hybrid", description="Retrieval mode: naive | semantic | hybrid")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query": "mind-bending psychological thrillers like Inception",
                    "top_k": 5,
                    "mode": "hybrid",
                }
            ]
        }
    }


class FilmSource(BaseModel):
    """A single film result returned as a source."""
    film_id:      int
    title:        str
    year:         str
    director:     Optional[str]
    genres:       list[str]
    vote_average: Optional[float]
    poster_url:   Optional[str]   # Full TMDB image URL
    overview:     str
    relevance_score: float


class SearchResponse(BaseModel):
    """Full API response for a /search request."""
    query:       str
    mode:        RetrievalMode
    answer:      str
    sources:     list[FilmSource]
    latency_ms:  dict[str, float]  # {semantic: X, bm25: Y, fusion: Z, rerank: W, llm: V, total: T}
    tokens_used: Optional[int] = None
    trace_url:   Optional[str] = None   # LangSmith trace URL


class HealthResponse(BaseModel):
    status:      Literal["ok", "degraded", "down"]
    qdrant:      bool
    models_loaded: bool
    film_count:  Optional[int] = None
    timestamp:   float = Field(default_factory=time.time)


class BenchmarkResult(BaseModel):
    mode:              RetrievalMode
    faithfulness:      float
    answer_relevancy:  float
    context_precision: float
    context_recall:    float
    avg_latency_ms:    float
    num_questions:     int


class BenchmarkResponse(BaseModel):
    results:      list[BenchmarkResult]
    generated_at: str
    notes:        str = ""
