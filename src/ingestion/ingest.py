"""
CineRAG — Ingestion Pipeline
Loads raw_movies.json → chunks → embeds → upserts to Qdrant
Also builds and saves the BM25 index to disk.
"""

import json
import pickle
import time
from pathlib import Path

from loguru import logger
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, OptimizersConfigDiff
)
from rank_bm25 import BM25Okapi

from src.config import get_settings
from src.models import FilmChunk
from src.ingestion.chunker import chunk_all_films

load_dotenv()

DATA_DIR      = Path(__file__).parent.parent.parent / "data"
RAW_FILE      = DATA_DIR / "raw_movies.json"
BM25_FILE     = DATA_DIR / "bm25_index.pkl"
UPSERT_BATCH  = 100   # Points per Qdrant upsert batch


# ── BM25 Index Builder ─────────────────────────────────────────────────────

def build_bm25_index(index_chunks: list[FilmChunk]) -> None:
    """Tokenise all chunk texts and build a BM25Okapi index. Save to disk."""
    logger.info("Building BM25 index...")

    # Simple whitespace tokeniser (good enough for film metadata)
    tokenized_corpus = [chunk.text.lower().split() for chunk in index_chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    # Save index + chunk list (we need the list to map BM25 scores → chunk_ids)
    payload = {
        "bm25":       bm25,
        "chunk_ids":  [c.chunk_id  for c in index_chunks],
        "film_ids":   [c.film_id   for c in index_chunks],
        "texts":      [c.text      for c in index_chunks],
        "metadata":   [c.metadata  for c in index_chunks],
    }
    with open(BM25_FILE, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    logger.success(f"BM25 index saved → {BM25_FILE} ({len(index_chunks)} documents)")


# ── Qdrant Ingestion ───────────────────────────────────────────────────────

def ingest_to_qdrant(
    index_chunks: list[FilmChunk],
    model: SentenceTransformer,
    client: QdrantClient,
    settings,
) -> None:
    """Embed all index chunks and upsert to Qdrant in batches."""

    # (Re)create collection
    collections = [c.name for c in client.get_collections().collections]
    if settings.qdrant_collection in collections:
        logger.warning(f"Collection '{settings.qdrant_collection}' exists — deleting and recreating...")
        client.delete_collection(settings.qdrant_collection)

    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=VectorParams(
            size=settings.embedding_dim,
            distance=Distance.COSINE,
        ),
        optimizers_config=OptimizersConfigDiff(
            indexing_threshold=20_000,  # Build HNSW after bulk load
        ),
    )
    logger.info(f"Created Qdrant collection '{settings.qdrant_collection}'")

    # Batch embed and upsert
    total = len(index_chunks)
    upserted = 0
    start = time.time()

    for i in range(0, total, UPSERT_BATCH):
        batch = index_chunks[i:i + UPSERT_BATCH]
        texts = [c.text for c in batch]

        # Embed batch
        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

        # Build Qdrant points
        points = [
            PointStruct(
                id      = abs(hash(c.chunk_id)) % (10 ** 12),  # Stable numeric ID
                vector  = emb.tolist(),
                payload = {
                    **c.metadata,
                    "chunk_id":   c.chunk_id,
                    "chunk_type": c.chunk_type,
                    "parent_id":  c.parent_id,
                    "text":       c.text,
                },
            )
            for c, emb in zip(batch, embeddings)
        ]

        client.upsert(collection_name=settings.qdrant_collection, points=points)
        upserted += len(points)

        pct = (i + len(batch)) / total * 100
        elapsed = time.time() - start
        rate = upserted / elapsed if elapsed > 0 else 0
        logger.info(f"Upserted {upserted}/{total} ({pct:.1f}%) — {rate:.0f} pts/s")

    # Trigger HNSW index build
    client.update_collection(
        collection_name=settings.qdrant_collection,
        optimizers_config=OptimizersConfigDiff(indexing_threshold=0),
    )
    logger.success(f"Qdrant ingestion complete: {upserted} points in {time.time()-start:.1f}s")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    settings = get_settings()

    # Load raw films
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"raw_movies.json not found at {RAW_FILE}. "
            "Run `python data/fetch_movies.py` first."
        )
    logger.info(f"Loading films from {RAW_FILE}...")
    with open(RAW_FILE, "r", encoding="utf-8") as f:
        raw_films = json.load(f)
    logger.info(f"Loaded {len(raw_films)} raw films")

    # Chunk films
    index_chunks, parent_chunks = chunk_all_films(raw_films)
    logger.info(f"Total index chunks: {len(index_chunks)}")

    # Load embedding model
    logger.info(f"Loading embedding model: {settings.embedding_model}")
    model = SentenceTransformer(settings.embedding_model)

    # Connect to Qdrant
    logger.info(f"Connecting to Qdrant at {settings.qdrant_url}...")
    client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)

    # Build BM25 index
    build_bm25_index(index_chunks)

    # Ingest to Qdrant
    ingest_to_qdrant(index_chunks, model, client, settings)

    logger.success(
        f"✅ Ingestion complete!\n"
        f"   • {len(raw_films)} films processed\n"
        f"   • {len(index_chunks)} chunks in Qdrant\n"
        f"   • BM25 index saved to {BM25_FILE}"
    )


if __name__ == "__main__":
    main()
