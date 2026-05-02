"""
CineRAG — Reciprocal Rank Fusion (RRF)
Merges ranked lists from semantic and BM25 retrievers.

Formula: RRF(d) = Σ 1 / (k + rank(d, list))  where k=60
"""

from __future__ import annotations
from loguru import logger
from src.config import get_settings


def reciprocal_rank_fusion(
    *ranked_lists: list[dict],
    k: int | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """
    Merge N ranked lists using RRF. Deduplicates by film_id.

    Args:
        *ranked_lists: Pre-sorted result dicts with {film_id, metadata, text, score}.
        k:     RRF constant (default 60)
        top_k: Results to return (default from settings)

    Returns:
        Fused, deduplicated, sorted list with rrf_score added.
    """
    settings = get_settings()
    k     = k     or settings.rrf_k
    top_k = top_k or settings.fusion_top_k

    film_scores: dict[int, float] = {}
    film_data:   dict[int, dict]  = {}

    for ranked_list in ranked_lists:
        for rank, result in enumerate(ranked_list, start=1):
            film_id = result["film_id"]
            film_scores[film_id] = film_scores.get(film_id, 0.0) + 1.0 / (k + rank)

            # Keep result with highest original score as representative
            if film_id not in film_data or result.get("score", 0) > film_data[film_id].get("score", 0):
                film_data[film_id] = result

    sorted_ids = sorted(film_scores, key=lambda fid: film_scores[fid], reverse=True)

    fused = []
    for film_id in sorted_ids[:top_k]:
        entry = dict(film_data[film_id])
        entry["rrf_score"] = film_scores[film_id]
        fused.append(entry)

    logger.debug(f"RRF: {sum(len(l) for l in ranked_lists)} results → {len(fused)} fused")
    return fused
