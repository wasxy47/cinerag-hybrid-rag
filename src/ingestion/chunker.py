"""
CineRAG — Parent-Child Chunking Strategy
Transforms raw film documents into hierarchical chunks for indexing.

Strategy:
  Parent chunk  → full rich text of the film (for LLM context)
  Child chunks  → individual field chunks (for precise retrieval)
    - overview_chunk   : the film's overview/synopsis
    - cast_chunk       : director + cast narrative
    - keywords_chunk   : genre + keywords narrative
    - combined_chunk   : tagline + genres + overview (best for hybrid retrieval)

Each child stores its parent_id to allow parent-context retrieval after
a child document is matched by search.
"""

from __future__ import annotations
from typing import Any
from loguru import logger

from src.models import FilmDocument, FilmChunk, CastMember


TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


def _year(release_date: str) -> str:
    return release_date[:4] if release_date and len(release_date) >= 4 else "N/A"


def _build_cast_text(cast: list[CastMember], director: str | None) -> str:
    parts = []
    if director:
        parts.append(f"Directed by {director}.")
    if cast:
        top = cast[:5]
        names = ", ".join(m.name for m in top)
        chars = "; ".join(f"{m.name} as {m.character}" for m in top if m.character)
        parts.append(f"Stars: {names}.")
        if chars:
            parts.append(f"Characters include: {chars}.")
    return " ".join(parts) if parts else ""


def _build_keywords_text(genres: list[str], keywords: list[str]) -> str:
    parts = []
    if genres:
        parts.append(f"Genres: {', '.join(genres)}.")
    if keywords:
        parts.append(f"Themes and keywords: {', '.join(keywords[:15])}.")
    return " ".join(parts) if parts else ""


def _build_parent_text(film: FilmDocument) -> str:
    """Full rich text representation of the film — used as LLM context."""
    year = _year(film.release_date)
    lines = [f"{film.title} ({year})."]
    if film.tagline:
        lines.append(f'"{film.tagline}"')
    if film.overview:
        lines.append(film.overview)
    if film.genres:
        lines.append(f"Genres: {', '.join(film.genres)}.")
    if film.director:
        lines.append(f"Directed by {film.director}.")
    if film.cast:
        top = [m.name for m in film.cast[:5]]
        lines.append(f"Cast: {', '.join(top)}.")
    if film.keywords:
        lines.append(f"Keywords: {', '.join(film.keywords[:10])}.")
    if film.runtime:
        lines.append(f"Runtime: {film.runtime} minutes.")
    if film.vote_average:
        lines.append(f"Rating: {film.vote_average:.1f}/10 ({film.vote_count} votes).")
    if film.original_language and film.original_language != "en":
        lines.append(f"Original language: {film.original_language.upper()}.")
    if film.production_countries:
        lines.append(f"Countries: {', '.join(film.production_countries[:3])}.")
    return " ".join(lines)


def _build_combined_text(film: FilmDocument) -> str:
    """Tagline + genres + full overview — best for dense retrieval."""
    parts = []
    if film.tagline:
        parts.append(film.tagline)
    if film.genres:
        parts.append(f"Genres: {', '.join(film.genres)}.")
    if film.keywords:
        parts.append(f"Topics: {', '.join(film.keywords[:8])}.")
    if film.overview:
        parts.append(film.overview)
    return " ".join(parts)


def _metadata(film: FilmDocument) -> dict:
    """Minimal payload to store in Qdrant alongside each chunk."""
    return {
        "film_id":       film.id,
        "title":         film.title,
        "release_year":  _year(film.release_date),
        "director":      film.director,
        "genres":        film.genres,
        "vote_average":  film.vote_average,
        "vote_count":    film.vote_count,
        "overview":      film.overview,
        "tagline":       film.tagline,
        "cast":          [m.name for m in film.cast[:5]],
        "keywords":      film.keywords[:10],
        "runtime":       film.runtime,
        "poster_url":    f"{TMDB_IMAGE_BASE}{film.poster_path}" if film.poster_path else None,
        "original_language": film.original_language,
        "popularity":    film.popularity,
    }


def chunk_film(film: FilmDocument) -> list[FilmChunk]:
    """
    Produces 5 chunks per film:
      1. parent   — full rich text (not indexed in Qdrant; stored for context)
      2. overview — synopsis only
      3. cast     — director + cast narrative
      4. keywords — genre + keyword narrative
      5. combined — best for dense vector retrieval (this is what we index)

    In practice we index chunk types: combined, overview, cast, keywords
    The parent chunk is stored as metadata for LLM context assembly.
    """
    if not film.overview or not film.title:
        return []

    year = _year(film.release_date)
    parent_id = str(film.id)
    meta = _metadata(film)

    chunks = []

    # ── Parent (stored for LLM context, not embedded) ──────────────────
    chunks.append(FilmChunk(
        chunk_id   = f"{film.id}_parent",
        parent_id  = parent_id,
        chunk_type = "parent",
        film_id    = film.id,
        film_title = film.title,
        release_year = year,
        text       = _build_parent_text(film),
        metadata   = meta,
    ))

    # ── Combined (primary embedding chunk) ─────────────────────────────
    combined_text = _build_combined_text(film)
    if combined_text:
        chunks.append(FilmChunk(
            chunk_id   = f"{film.id}_combined",
            parent_id  = parent_id,
            chunk_type = "combined",
            film_id    = film.id,
            film_title = film.title,
            release_year = year,
            text       = combined_text,
            metadata   = meta,
        ))

    # ── Overview chunk ────────────────────────────────────────────────
    if film.overview:
        chunks.append(FilmChunk(
            chunk_id   = f"{film.id}_overview",
            parent_id  = parent_id,
            chunk_type = "overview",
            film_id    = film.id,
            film_title = film.title,
            release_year = year,
            text       = f"{film.title} ({year}). {film.overview}",
            metadata   = meta,
        ))

    # ── Cast chunk ────────────────────────────────────────────────────
    cast_text = _build_cast_text(film.cast, film.director)
    if cast_text:
        chunks.append(FilmChunk(
            chunk_id   = f"{film.id}_cast",
            parent_id  = parent_id,
            chunk_type = "cast",
            film_id    = film.id,
            film_title = film.title,
            release_year = year,
            text       = f"{film.title} ({year}). {cast_text}",
            metadata   = meta,
        ))

    # ── Keywords chunk ────────────────────────────────────────────────
    kw_text = _build_keywords_text(film.genres, film.keywords)
    if kw_text:
        chunks.append(FilmChunk(
            chunk_id   = f"{film.id}_keywords",
            parent_id  = parent_id,
            chunk_type = "keywords",
            film_id    = film.id,
            film_title = film.title,
            release_year = year,
            text       = f"{film.title} ({year}). {kw_text}",
            metadata   = meta,
        ))

    return chunks


def chunk_all_films(films: list[dict]) -> tuple[list[FilmChunk], list[FilmChunk]]:
    """
    Process all films and separate into:
      - index_chunks: chunks that will be embedded and stored in Qdrant
      - parent_chunks: full-text parent chunks for LLM context
    """
    index_chunks  = []
    parent_chunks = []
    skipped = 0

    for film_dict in films:
        try:
            film = FilmDocument(**film_dict)
            chunks = chunk_film(film)
            if not chunks:
                skipped += 1
                continue
            for c in chunks:
                if c.chunk_type == "parent":
                    parent_chunks.append(c)
                else:
                    index_chunks.append(c)
        except Exception as e:
            logger.warning(f"Failed to chunk film {film_dict.get('id', '?')}: {e}")
            skipped += 1

    logger.info(
        f"Chunking complete: {len(index_chunks)} index chunks, "
        f"{len(parent_chunks)} parent chunks, {skipped} films skipped"
    )
    return index_chunks, parent_chunks
