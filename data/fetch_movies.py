"""
CineRAG — TMDB Movie Data Fetcher
Fetches 5000+ films with full metadata (cast, keywords, genres, etc.)
and saves them to data/raw_movies.json
"""

import os
import json
import time
import asyncio
import aiohttp
from pathlib import Path
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
TMDB_BASE    = "https://api.themoviedb.org/3"
DATA_DIR     = Path(__file__).parent
OUTPUT_FILE  = DATA_DIR / "raw_movies.json"

# Target at least 5000 movies — we'll pull pages across popular genres
TARGET_MOVIES = 5000
MAX_PAGES     = 250   # TMDB caps at 500 pages per discover endpoint
CONCURRENCY   = 10    # Simultaneous requests (stay within TMDB rate limits)

# Genre IDs to cycle through for diversity
GENRE_IDS = [
    28,    # Action
    12,    # Adventure
    16,    # Animation
    35,    # Comedy
    80,    # Crime
    99,    # Documentary
    18,    # Drama
    10751, # Family
    14,    # Fantasy
    36,    # History
    27,    # Horror
    10402, # Music
    9648,  # Mystery
    10749, # Romance
    878,   # Science Fiction
    10770, # TV Movie
    53,    # Thriller
    10752, # War
    37,    # Western
]

# ── Helpers ────────────────────────────────────────────────────────────────

def tmdb_params(extra: dict = None) -> dict:
    params = {"api_key": TMDB_API_KEY, "language": "en-US"}
    if extra:
        params.update(extra)
    return params


async def fetch_json(session: aiohttp.ClientSession, url: str, params: dict, retries: int = 3) -> dict | None:
    for attempt in range(retries):
        try:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status == 429:  # Rate limited
                    wait = int(resp.headers.get("Retry-After", 10))
                    logger.warning(f"Rate limited. Waiting {wait}s...")
                    await asyncio.sleep(wait)
                    continue
                if resp.status != 200:
                    logger.warning(f"HTTP {resp.status} for {url}")
                    return None
                return await resp.json()
        except Exception as e:
            if attempt == retries - 1:
                logger.error(f"Failed after {retries} attempts: {e}")
                return None
            await asyncio.sleep(2 ** attempt)
    return None


async def fetch_movie_ids(session: aiohttp.ClientSession) -> list[int]:
    """Discover movie IDs across genres with popularity filter."""
    movie_ids = set()
    sem = asyncio.Semaphore(CONCURRENCY)

    async def fetch_page(genre_id: int, page: int):
        async with sem:
            data = await fetch_json(session, f"{TMDB_BASE}/discover/movie", tmdb_params({
                "with_genres": genre_id,
                "sort_by": "popularity.desc",
                "vote_count.gte": 50,     # Filter out obscure films
                "page": page,
            }))
            if data and "results" in data:
                return [m["id"] for m in data["results"]]
            return []

    # Build task list
    tasks = []
    pages_per_genre = max(1, TARGET_MOVIES // (len(GENRE_IDS) * 20))  # ~20 results/page
    for genre_id in GENRE_IDS:
        for page in range(1, min(pages_per_genre + 1, 501)):
            tasks.append(fetch_page(genre_id, page))

    logger.info(f"Fetching {len(tasks)} discovery pages across {len(GENRE_IDS)} genres...")
    results = await asyncio.gather(*tasks)
    for ids in results:
        movie_ids.update(ids)

    logger.info(f"Discovered {len(movie_ids)} unique movie IDs")
    return list(movie_ids)


async def fetch_movie_details(session: aiohttp.ClientSession, movie_id: int) -> dict | None:
    """Fetch full details for a single movie: details + credits + keywords."""
    sem = asyncio.Semaphore(CONCURRENCY)

    async with sem:
        # Fetch all three endpoints in parallel
        detail_task  = fetch_json(session, f"{TMDB_BASE}/movie/{movie_id}", tmdb_params({"append_to_response": "credits,keywords,release_dates"}))
        data = await detail_task

        if not data or not data.get("title"):
            return None

        # Parse cast (top 10 actors)
        credits = data.get("credits", {})
        cast = [
            {"name": m["name"], "character": m.get("character", "")}
            for m in credits.get("cast", [])[:10]
            if m.get("name")
        ]
        director = next(
            (m["name"] for m in credits.get("crew", []) if m.get("job") == "Director"),
            None
        )

        # Parse keywords
        keywords = [k["name"] for k in data.get("keywords", {}).get("keywords", [])[:20]]

        # Parse genres
        genres = [g["name"] for g in data.get("genres", [])]

        # Parse production countries
        countries = [c["iso_3166_1"] for c in data.get("production_countries", [])]

        # Build enriched film document
        film = {
            "id":           data["id"],
            "title":        data["title"],
            "original_title": data.get("original_title", ""),
            "tagline":      data.get("tagline", ""),
            "overview":     data.get("overview", ""),
            "genres":       genres,
            "keywords":     keywords,
            "cast":         cast,
            "director":     director,
            "release_date": data.get("release_date", ""),
            "runtime":      data.get("runtime"),
            "vote_average": data.get("vote_average"),
            "vote_count":   data.get("vote_count"),
            "popularity":   data.get("popularity"),
            "budget":       data.get("budget"),
            "revenue":      data.get("revenue"),
            "poster_path":  data.get("poster_path", ""),
            "backdrop_path": data.get("backdrop_path", ""),
            "original_language": data.get("original_language", ""),
            "production_countries": countries,
            "status":       data.get("status", ""),
            "spoken_languages": [l.get("english_name", "") for l in data.get("spoken_languages", [])],
        }
        return film


async def main():
    if not TMDB_API_KEY:
        raise ValueError("TMDB_API_KEY not set in environment")

    logger.info("🎬 CineRAG TMDB Movie Fetcher starting...")
    start = time.time()

    async with aiohttp.ClientSession() as session:
        # Step 1: Discover movie IDs
        movie_ids = await fetch_movie_ids(session)
        logger.info(f"Total unique IDs to fetch: {len(movie_ids)}")

        # Step 2: Fetch full details in batches
        movies = []
        batch_size = 50
        failed = 0

        for i in range(0, len(movie_ids), batch_size):
            batch = movie_ids[i:i + batch_size]
            tasks = [fetch_movie_details(session, mid) for mid in batch]
            results = await asyncio.gather(*tasks)

            for film in results:
                if film and film.get("overview"):  # Skip films without overview
                    movies.append(film)
                else:
                    failed += 1

            # Progress
            total_done = i + len(batch)
            pct = (total_done / len(movie_ids)) * 100
            logger.info(f"Progress: {total_done}/{len(movie_ids)} ({pct:.1f}%) — {len(movies)} valid films")

            # Polite delay between batches
            await asyncio.sleep(0.3)

            # Early exit if we have enough
            if len(movies) >= TARGET_MOVIES:
                logger.info(f"Reached target of {TARGET_MOVIES} films. Stopping early.")
                break

    # Save results
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(movies, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - start
    logger.success(
        f"✅ Done! Fetched {len(movies)} films ({failed} skipped) in {elapsed:.1f}s\n"
        f"   Output: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    asyncio.run(main())
