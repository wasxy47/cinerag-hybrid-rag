"""
CineRAG — RAGAS Evaluation Dataset Generator
Generates ~20 synthetic Q&A pairs from the raw movie data.
"""

import json
import random
from pathlib import Path
from loguru import logger

DATA_DIR   = Path(__file__).parent.parent.parent / "data"
RAW_FILE   = DATA_DIR / "raw_movies.json"
EVAL_FILE  = DATA_DIR / "eval_dataset.json"

# Hand-crafted eval questions that test different retrieval modes
TEMPLATE_QUERIES = [
    ("mind-bending psychological thrillers", ["Inception", "Shutter Island", "Black Swan", "Memento"]),
    ("emotional Korean films with twist endings", ["Parasite", "Oldboy", "A Tale of Two Sisters"]),
    ("slow-burn atmospheric horror films", ["The Witch", "Midsommar", "Hereditary", "The Lighthouse"]),
    ("animated films for adults with deep themes", ["Spirited Away", "Akira", "Grave of the Fireflies"]),
    ("Christopher Nolan films", ["Inception", "Interstellar", "The Dark Knight", "Dunkirk", "Tenet"]),
    ("science fiction films about artificial intelligence", ["Ex Machina", "Her", "Blade Runner 2049"]),
    ("crime films with complex morality", ["No Country for Old Men", "Fargo", "Prisoners", "Zodiac"]),
    ("romantic dramas set in different time periods", ["Atonement", "Pride and Prejudice", "La La Land"]),
    ("action films with strong female leads", ["Mad Max: Fury Road", "Kill Bill", "Atomic Blonde"]),
    ("found footage horror films", ["The Blair Witch Project", "REC", "Cloverfield", "Paranormal Activity"]),
    ("biographical films about musicians", ["Bohemian Rhapsody", "Rocketman", "Ray", "Walk the Line"]),
    ("post-apocalyptic survival films", ["The Road", "Mad Max", "28 Days Later", "Children of Men"]),
    ("dark comedy films about death and existentialism", ["The Death of Stalin", "In Bruges", "Four Lions"]),
    ("heist films with ensemble casts", ["Ocean's Eleven", "Heat", "The Italian Job", "Baby Driver"]),
    ("coming-of-age films set in the 1980s", ["Stand by Me", "The Breakfast Club", "Ferris Bueller"]),
    ("war films from a soldier's perspective", ["Full Metal Jacket", "Platoon", "Apocalypse Now", "1917"]),
    ("films about time travel with complex narratives", ["Primer", "Looper", "Interstellar", "Tenet"]),
    ("supernatural horror films with religious themes", ["The Exorcist", "Rosemary's Baby", "Hereditary"]),
    ("silent or minimal dialogue films", ["A Quiet Place", "Hanna", "Drive", "Gravity"]),
    ("anthology horror films", ["V/H/S", "Trick r Treat", "Creepshow", "The House That Draco Built"]),
]


def load_films(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_matching_films(films: list[dict], expected_titles: list[str]) -> list[str]:
    """Find films in our dataset that match expected titles (fuzzy)."""
    found = []
    for film in films:
        title = film.get("title", "").lower()
        for expected in expected_titles:
            if expected.lower() in title or title in expected.lower():
                found.append(film["title"])
                break
    return found[:4]  # Max 4 ground truth films


def generate_dataset() -> list[dict]:
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"raw_movies.json not found at {RAW_FILE}")

    films = load_films(RAW_FILE)
    logger.info(f"Loaded {len(films)} films for eval dataset generation")

    dataset = []
    for query, expected_titles in TEMPLATE_QUERIES:
        ground_truth_films = find_matching_films(films, expected_titles)
        if not ground_truth_films:
            ground_truth_films = expected_titles[:2]  # Fall back to expected if not in dataset

        ground_truth = (
            f"Good recommendations for '{query}' include: "
            + ", ".join(ground_truth_films)
            + "."
        )

        dataset.append({
            "question":     query,
            "ground_truth": ground_truth,
        })

    # Shuffle for variety
    random.seed(42)
    random.shuffle(dataset)

    # Save
    with open(EVAL_FILE, "w") as f:
        json.dump(dataset, f, indent=2)

    logger.success(f"Generated {len(dataset)} eval pairs → {EVAL_FILE}")
    return dataset


if __name__ == "__main__":
    generate_dataset()
