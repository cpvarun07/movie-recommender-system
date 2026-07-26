"""
train_model.py
----------------
Data Preprocessing + Content-Based Recommendation Model Pipeline
for the TMDB 5000 Movie Dataset.

Pipeline:
1. Load & merge tmdb_5000_movies.csv and tmdb_5000_credits.csv
2. Select relevant features
3. Safely parse stringified-JSON columns (genres, keywords, cast, crew)
4. Clean tokens (strip spaces to avoid token collisions in the vectorizer)
5. Build a unified "tags" text soup
6. Vectorize with CountVectorizer (Bag-of-Words, max_features=5000)
7. Compute cosine similarity across all movies
8. Persist movies_dict.pkl and similarity.pkl for the Streamlit app

Run:
    python src/train_model.py
"""

import ast
import logging
import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

MOVIES_CSV = DATA_DIR / "tmdb_5000_movies.csv"
CREDITS_CSV = DATA_DIR / "tmdb_5000_credits.csv"

MOVIES_DICT_PKL = MODEL_DIR / "movies_dict.pkl"
SIMILARITY_PKL = MODEL_DIR / "similarity.pkl"

TOP_N_CAST = 3
MAX_FEATURES = 5000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("train_model")


# --------------------------------------------------------------------------
# Step 1: Load & merge datasets
# --------------------------------------------------------------------------
def load_data(movies_path: Path, credits_path: Path) -> pd.DataFrame:
    """Load the two TMDB CSVs and merge them into a single DataFrame."""
    if not movies_path.exists():
        raise FileNotFoundError(
            f"Could not find '{movies_path}'. "
            "Download tmdb_5000_movies.csv from Kaggle and place it in the data/ folder."
        )
    if not credits_path.exists():
        raise FileNotFoundError(
            f"Could not find '{credits_path}'. "
            "Download tmdb_5000_credits.csv from Kaggle and place it in the data/ folder."
        )

    logger.info("Loading movies from %s", movies_path)
    movies = pd.read_csv(movies_path)

    logger.info("Loading credits from %s", credits_path)
    credits = pd.read_csv(credits_path)

    # credits.csv has columns: movie_id, title, cast, crew
    # movies.csv has columns:  id, title, overview, genres, keywords, ...
    # Merge on the numeric id (more reliable than title, which can have duplicates).
    credits_renamed = credits.rename(columns={"movie_id": "id"})
    merged = movies.merge(
        credits_renamed[["id", "cast", "crew"]],
        on="id",
        how="inner",
    )

    logger.info("Merged dataset shape: %s", merged.shape)
    return merged


# --------------------------------------------------------------------------
# Step 2: Feature selection
# --------------------------------------------------------------------------
def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the columns needed for the content-based model."""
    required_cols = ["id", "title", "overview", "genres", "keywords", "cast", "crew"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Expected columns missing from merged dataframe: {missing}")

    subset = df[required_cols].copy()
    subset = subset.rename(columns={"id": "movie_id"})
    return subset


# --------------------------------------------------------------------------
# Step 3: Safe JSON-string parsing helpers
# --------------------------------------------------------------------------
def _safe_literal_eval(value):
    """Safely parse a stringified list/dict; return [] on any failure."""
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError, TypeError):
        return []


def parse_names(value) -> list:
    """Extract the 'name' field from a list of dicts, e.g. genres/keywords."""
    parsed = _safe_literal_eval(value)
    return [item.get("name", "") for item in parsed if isinstance(item, dict)]


def parse_top_cast(value, top_n: int = TOP_N_CAST) -> list:
    """Extract the top-N actor names from the cast JSON string."""
    parsed = _safe_literal_eval(value)
    names = [item.get("name", "") for item in parsed if isinstance(item, dict)]
    return names[:top_n]


def parse_director(value) -> list:
    """Extract the director's name from the crew JSON string."""
    parsed = _safe_literal_eval(value)
    for item in parsed:
        if isinstance(item, dict) and item.get("job") == "Director":
            return [item.get("name", "")]
    return []


def strip_spaces(tokens: list) -> list:
    """Remove internal spaces from each token so multi-word names/genres
    become single tokens (e.g. 'Science Fiction' -> 'ScienceFiction',
    'Sam Worthington' -> 'SamWorthington'). This prevents the vectorizer
    from splitting a person's first/last name into separate, colliding tokens."""
    return [str(token).replace(" ", "") for token in tokens if token]


# --------------------------------------------------------------------------
# Step 4: Build the "tags" soup
# --------------------------------------------------------------------------
def build_tags(df: pd.DataFrame) -> pd.DataFrame:
    """Parse JSON columns, clean tokens, and combine everything into a
    single 'tags' string per movie."""
    logger.info("Parsing genres...")
    df["genres"] = df["genres"].apply(parse_names).apply(strip_spaces)

    logger.info("Parsing keywords...")
    df["keywords"] = df["keywords"].apply(parse_names).apply(strip_spaces)

    logger.info("Parsing top %d cast members...", TOP_N_CAST)
    df["cast"] = df["cast"].apply(parse_top_cast).apply(strip_spaces)

    logger.info("Parsing director from crew...")
    df["crew"] = df["crew"].apply(parse_director).apply(strip_spaces)

    # overview is free text -> tokenize into a list of words
    df["overview"] = df["overview"].fillna("").apply(lambda text: text.split())

    # Combine every metadata source into a single list of tokens, then a string
    df["tags"] = (
        df["overview"] + df["genres"] + df["keywords"] + df["cast"] + df["crew"]
    )
    df["tags"] = df["tags"].apply(lambda tokens: " ".join(tokens).lower())

    return df


# --------------------------------------------------------------------------
# Step 5 & 6: Vectorize + cosine similarity
# --------------------------------------------------------------------------
def vectorize_and_compute_similarity(df: pd.DataFrame):
    """Convert the tags text into a Bag-of-Words matrix and compute the
    pairwise cosine similarity between every pair of movies."""
    if df["tags"].str.strip().eq("").all():
        raise ValueError("All 'tags' entries are empty — cannot vectorize.")

    logger.info(
        "Vectorizing text with CountVectorizer(max_features=%d, stop_words='english')",
        MAX_FEATURES,
    )
    cv = CountVectorizer(max_features=MAX_FEATURES, stop_words="english")
    vectors = cv.fit_transform(df["tags"]).toarray()

    logger.info("Computing cosine similarity matrix (%d x %d)...", len(df), len(df))
    similarity = cosine_similarity(vectors)

    return similarity


# --------------------------------------------------------------------------
# Step 7: Persist artifacts
# --------------------------------------------------------------------------
def save_artifacts(df: pd.DataFrame, similarity, model_dir: Path):
    model_dir.mkdir(parents=True, exist_ok=True)

    final_df = df[["movie_id", "title", "tags"]].reset_index(drop=True)

    with open(model_dir / "movies_dict.pkl", "wb") as f:
        pickle.dump(final_df.to_dict(), f)
    logger.info("Saved %s", model_dir / "movies_dict.pkl")

    with open(model_dir / "similarity.pkl", "wb") as f:
        pickle.dump(similarity, f)
    logger.info("Saved %s", model_dir / "similarity.pkl")


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def main():
    try:
        merged = load_data(MOVIES_CSV, CREDITS_CSV)
        features = select_features(merged)

        # Drop rows with a missing title (can't recommend/display these)
        before = len(features)
        features = features.dropna(subset=["title"]).reset_index(drop=True)
        if len(features) < before:
            logger.warning("Dropped %d rows with missing titles", before - len(features))

        tagged = build_tags(features)
        similarity = vectorize_and_compute_similarity(tagged)
        save_artifacts(tagged, similarity, MODEL_DIR)

        logger.info("✅ Training pipeline completed successfully.")
        logger.info("Movies processed: %d", len(tagged))

    except FileNotFoundError as e:
        logger.error("Missing input file: %s", e)
        sys.exit(1)
    except KeyError as e:
        logger.error("Data schema issue: %s", e)
        sys.exit(1)
    except ValueError as e:
        logger.error("Processing error: %s", e)
        sys.exit(1)
    except Exception as e:  # noqa: BLE001 - top-level safety net for a CLI script
        logger.exception("Unexpected error during training pipeline: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
