"""
CineRAG — Retrieval Unit Tests
"""
import pytest
from src.retrieval.fusion import reciprocal_rank_fusion


def make_result(film_id: int, score: float, source: str = "semantic") -> dict:
    return {
        "film_id": film_id,
        "score": score,
        "text": f"Film {film_id} overview text",
        "metadata": {"film_id": film_id, "title": f"Film {film_id}", "overview": "test"},
        "source": source,
    }


class TestRRFFusion:
    def test_deduplication(self):
        """Films appearing in both lists should have higher score."""
        semantic = [make_result(1, 0.9), make_result(2, 0.8), make_result(3, 0.7)]
        bm25     = [make_result(1, 5.0, "bm25"), make_result(4, 4.0, "bm25"), make_result(5, 3.0, "bm25")]

        fused = reciprocal_rank_fusion(semantic, bm25, k=60, top_k=5)
        film_ids = [r["film_id"] for r in fused]

        # Film 1 appears in both lists — should rank first
        assert film_ids[0] == 1

    def test_top_k_respected(self):
        semantic = [make_result(i, float(10-i)) for i in range(1, 11)]
        bm25     = [make_result(i, float(10-i), "bm25") for i in range(1, 11)]
        fused = reciprocal_rank_fusion(semantic, bm25, top_k=5)
        assert len(fused) <= 5

    def test_rrf_score_present(self):
        semantic = [make_result(1, 0.9)]
        bm25     = [make_result(2, 5.0, "bm25")]
        fused = reciprocal_rank_fusion(semantic, bm25)
        assert all("rrf_score" in r for r in fused)

    def test_empty_list_handled(self):
        fused = reciprocal_rank_fusion([], [])
        assert fused == []

    def test_single_list(self):
        semantic = [make_result(i, float(10-i)) for i in range(1, 6)]
        fused = reciprocal_rank_fusion(semantic, top_k=3)
        assert len(fused) == 3


class TestChunker:
    def test_chunk_film_produces_chunks(self):
        from src.ingestion.chunker import chunk_film
        from src.models import FilmDocument

        film = FilmDocument(
            id=1,
            title="Test Film",
            overview="A fascinating test film about testing.",
            genres=["Drama", "Thriller"],
            keywords=["test", "drama"],
            cast=[],
            director="Test Director",
            release_date="2020-01-01",
            vote_average=7.5,
            vote_count=1000,
        )
        chunks = chunk_film(film)
        assert len(chunks) >= 2
        types = [c.chunk_type for c in chunks]
        assert "parent" in types
        assert "combined" in types or "overview" in types

    def test_film_without_overview_skipped(self):
        from src.ingestion.chunker import chunk_film
        from src.models import FilmDocument

        film = FilmDocument(id=2, title="Empty Film", overview="")
        chunks = chunk_film(film)
        assert chunks == []
