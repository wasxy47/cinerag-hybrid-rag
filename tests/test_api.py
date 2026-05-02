"""
CineRAG — FastAPI Integration Tests
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_pipeline():
    """Mock pipeline to avoid loading ML models in CI."""
    from src.models import SearchResponse, FilmSource
    pipeline = MagicMock()
    pipeline.search.return_value = SearchResponse(
        query="test query",
        mode="hybrid",
        answer="Here are some great films...",
        sources=[
            FilmSource(
                film_id=1,
                title="Test Film",
                year="2020",
                director="Test Director",
                genres=["Drama"],
                vote_average=8.0,
                poster_url=None,
                overview="A test film overview.",
                relevance_score=0.9,
            )
        ],
        latency_ms={"semantic": 50.0, "bm25": 30.0, "fusion": 5.0, "rerank": 100.0, "llm": 400.0, "total": 585.0},
        tokens_used=250,
    )
    return pipeline


def test_root_endpoint():
    """Test root returns service info."""
    with patch("api.main._pipeline", MagicMock()), \
         patch("api.main._qdrant", MagicMock()), \
         patch("api.main._settings", MagicMock()):
        from api.main import app
        client = TestClient(app)
        res = client.get("/")
        # Root should be reachable (even if pipeline not init in test)
        assert res.status_code in [200, 503]


def test_search_request_validation():
    """Test that invalid search requests are rejected."""
    from src.models import SearchRequest
    import pytest

    with pytest.raises(Exception):
        SearchRequest(query="ab", top_k=5, mode="hybrid")  # Too short (min 3)

    with pytest.raises(Exception):
        SearchRequest(query="valid query", top_k=100, mode="hybrid")  # top_k > 20

    valid = SearchRequest(query="great thrillers", top_k=5, mode="hybrid")
    assert valid.query == "great thrillers"
    assert valid.mode == "hybrid"


def test_rrf_integration():
    """Integration test for RRF with realistic data."""
    from src.retrieval.fusion import reciprocal_rank_fusion

    semantic_results = [
        {"film_id": 1, "score": 0.95, "text": "Inception film", "metadata": {"title": "Inception"}, "source": "semantic"},
        {"film_id": 2, "score": 0.88, "text": "Matrix film",    "metadata": {"title": "Matrix"},    "source": "semantic"},
        {"film_id": 3, "score": 0.82, "text": "Shutter Island", "metadata": {"title": "Shutter Island"}, "source": "semantic"},
    ]
    bm25_results = [
        {"film_id": 2, "score": 8.2, "text": "Matrix film",    "metadata": {"title": "Matrix"},    "source": "bm25"},
        {"film_id": 1, "score": 7.5, "text": "Inception film", "metadata": {"title": "Inception"}, "source": "bm25"},
        {"film_id": 4, "score": 6.1, "text": "Tenet film",     "metadata": {"title": "Tenet"},     "source": "bm25"},
    ]

    fused = reciprocal_rank_fusion(semantic_results, bm25_results, top_k=4)

    # Films 1 and 2 appear in both — should be top 2
    top_2 = {r["film_id"] for r in fused[:2]}
    assert 1 in top_2
    assert 2 in top_2
    assert len(fused) == 4
