"""
CineRAG — Configuration
Loads all environment variables with validation and sensible defaults.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from functools import lru_cache


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── API Keys ──────────────────────────────────────────────────────────
    tmdb_api_key:      str = Field(..., description="TMDB API key")
    groq_api_key:      str = Field(..., description="Groq API key")
    langsmith_api_key: str = Field(..., description="LangSmith API key")

    # ── LangSmith ─────────────────────────────────────────────────────────
    langsmith_project:    str  = "cinerag"
    langsmith_tracing_v2: bool = True

    # ── Qdrant ────────────────────────────────────────────────────────────
    qdrant_host:       str = "localhost"
    qdrant_port:       int = 6333
    qdrant_collection: str = "cinerag_films"

    # ── Models ────────────────────────────────────────────────────────────
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model:  str = "BAAI/bge-reranker-base"
    llm_model:       str = "llama3-8b-8192"

    # ── Retrieval ─────────────────────────────────────────────────────────
    semantic_top_k: int = 20
    bm25_top_k:     int = 20
    fusion_top_k:   int = 10
    reranker_top_k: int = 5

    # ── App ───────────────────────────────────────────────────────────────
    app_host:  str = "0.0.0.0"
    app_port:  int = 8000
    log_level: str = "info"

    # ── Embedding dimensions ──────────────────────────────────────────────
    embedding_dim: int = 384  # all-MiniLM-L6-v2 output size

    # ── RRF ───────────────────────────────────────────────────────────────
    rrf_k: int = 60  # Standard RRF constant

    @property
    def qdrant_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton — call this everywhere."""
    return Settings()
