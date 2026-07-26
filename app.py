"""
app.py
------
Interactive Streamlit dashboard for the Content-Based Movie Recommendation
System. Loads the pre-trained artifacts (movies_dict.pkl, similarity.pkl),
lets the user pick a movie, and displays the top 5 most similar movies
with live posters fetched from the TMDB API.

Run:
    streamlit run app.py

Requires a TMDB API key — see README.md for setup instructions.
"""

import os
import pickle
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

MOVIES_DICT_PKL = MODEL_DIR / "movies_dict.pkl"
SIMILARITY_PKL = MODEL_DIR / "similarity.pkl"

TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
PLACEHOLDER_POSTER = "https://placehold.co/500x750?text=No+Poster+Available"
TOP_K_RECOMMENDATIONS = 5

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


# --------------------------------------------------------------------------
# TMDB API key resolution
# --------------------------------------------------------------------------
def get_api_key() -> str | None:
    """Resolve the TMDB API key from Streamlit secrets first, then an
    environment variable. Returns None if neither is configured."""
    try:
        if "TMDB_API_KEY" in st.secrets:
            return st.secrets["TMDB_API_KEY"]
    except Exception:
        # st.secrets raises if no secrets.toml exists at all — that's fine,
        # we just fall through to the environment variable.
        pass
    return os.environ.get("TMDB_API_KEY")


API_KEY = get_api_key()


# --------------------------------------------------------------------------
# Cached resource loaders
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading movie database...")
def load_movies() -> pd.DataFrame:
    """Load the movies_dict.pkl artifact into a DataFrame."""
    if not MOVIES_DICT_PKL.exists():
        st.error(
            f"Could not find `{MOVIES_DICT_PKL.name}` in the model/ folder. "
            "Run `python src/train_model.py` first to generate it."
        )
        st.stop()
    with open(MOVIES_DICT_PKL, "rb") as f:
        movies_dict = pickle.load(f)
    return pd.DataFrame(movies_dict)


@st.cache_resource(show_spinner="Loading similarity matrix...")
def load_similarity():
    """Load the precomputed cosine similarity matrix."""
    if not SIMILARITY_PKL.exists():
        st.error(
            f"Could not find `{SIMILARITY_PKL.name}` in the model/ folder. "
            "Run `python src/train_model.py` first to generate it."
        )
        st.stop()
    with open(SIMILARITY_PKL, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------
# TMDB poster fetching (cached per movie_id, with graceful fallback)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def fetch_poster(movie_id: int) -> str:
    """Fetch a movie's poster URL from TMDB. Falls back to a placeholder
    image on any network error, missing API key, or missing poster."""
    if not API_KEY:
        return PLACEHOLDER_POSTER

    url = f"https://api.themoviedb.org/3/movie/{movie_id}"
    params = {"api_key": API_KEY, "language": "en-US"}

    try:
        response = requests.get(url, params=params, timeout=6)
        response.raise_for_status()
        data = response.json()
        poster_path = data.get("poster_path")
        if not poster_path:
            return PLACEHOLDER_POSTER
        return f"{TMDB_IMAGE_BASE}{poster_path}"

    except requests.exceptions.Timeout:
        return PLACEHOLDER_POSTER
    except requests.exceptions.RequestException:
        # Covers connection errors, 4xx/5xx responses, bad JSON, etc.
        return PLACEHOLDER_POSTER
    except Exception:
        # Absolute last-resort catch so a poster failure never crashes the UI
        return PLACEHOLDER_POSTER


# --------------------------------------------------------------------------
# Recommendation logic
# --------------------------------------------------------------------------
def recommend(movie_title: str, movies: pd.DataFrame, similarity) -> list[dict]:
    """Return the top-K most similar movies to the given title."""
    matches = movies[movies["title"] == movie_title]
    if matches.empty:
        return []

    movie_index = matches.index[0]
    distances = similarity[movie_index]

    # Sort by similarity score, descending, skipping index 0 (the movie itself)
    similar_indices = sorted(
        list(enumerate(distances)), key=lambda x: x[1], reverse=True
    )[1 : TOP_K_RECOMMENDATIONS + 1]

    results = []
    for idx, score in similar_indices:
        row = movies.iloc[idx]
        results.append(
            {
                "title": row["title"],
                "movie_id": int(row["movie_id"]),
                "score": float(score),
            }
        )
    return results


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
def main():
    st.title("🎬 Content-Based Movie Recommender")
    st.caption(
        "Pick a movie you like, and get 5 similar recommendations based on "
        "genre, cast, crew, and plot."
    )

    if not API_KEY:
        st.warning(
            "⚠️ No TMDB API key found. Posters will show as placeholders. "
            "Set `TMDB_API_KEY` via `.streamlit/secrets.toml` or an environment "
            "variable — see README.md.",
            icon="⚠️",
        )

    movies = load_movies()
    similarity = load_similarity()

    movie_list = movies["title"].dropna().sort_values().unique().tolist()

    selected_movie = st.selectbox(
        "Search or select a movie:",
        options=movie_list,
        index=0 if movie_list else None,
        placeholder="Type to search...",
    )

    if st.button("Get Recommendations", type="primary"):
        if not selected_movie:
            st.info("Please select a movie first.")
            return

        with st.spinner("Finding similar movies..."):
            recommendations = recommend(selected_movie, movies, similarity)

        if not recommendations:
            st.error("Sorry, no recommendations could be found for that title.")
            return

        st.subheader(f"Because you liked *{selected_movie}*:")
        cols = st.columns(len(recommendations))

        for col, rec in zip(cols, recommendations):
            with col:
                poster_url = fetch_poster(rec["movie_id"])
                st.image(poster_url, use_container_width=True)
                st.markdown(f"**{rec['title']}**")
                st.caption(f"Similarity: {rec['score']:.0%}")


if __name__ == "__main__":
    main()
