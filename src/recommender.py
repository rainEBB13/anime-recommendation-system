"""
Helper functions for the anime recommender (V1 content-based).

Contains:
- Title lookup (`find_anime`, `AnimeNotFoundError`)
- Genre-only baseline (`recommend_by_genre`)
- Synopsis-only TF-IDF baseline (`recommend_by_synopsis`)
- Aligned artifact builder (`build_combined_artifacts`)
- Final V1 late-fusion recommender (`recommend_combined`)

Note: written to run on Python 3.9+.
"""

import warnings
from difflib import get_close_matches
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer

# Columns shown in the baseline recommendation tables (similarity is added).
DEFAULT_OUTPUT_COLUMNS = ["Name", "Genres", "Type", "Rating"]

# Columns returned by the V1 combined recommender.
COMBINED_OUTPUT_COLUMNS = [
    "Name",
    "Genres",
    "Rating",
    "Genre Similarity",
    "Synopsis Similarity",
    "Combined Similarity",
]


class AnimeNotFoundError(ValueError):
    """Raised when a title can't be matched to any anime in the dataset."""


def _as_float_genre_matrix(genre_matrix: np.ndarray) -> np.ndarray:
    """Ensure genre vectors are floating-point before cosine_similarity."""
    matrix = np.asarray(genre_matrix)
    if np.issubdtype(matrix.dtype, np.floating):
        return matrix
    return matrix.astype(np.float64)


def find_anime(
    title: str,
    anime_df: pd.DataFrame,
    title_columns: Sequence[str] = ("Name", "English name"),
) -> int:
    """
    Return the row POSITION (0, 1, 2, ...) of `title` in `anime_df`.

    - Matching is exact but ignores upper/lower case and surrounding spaces.
    - `Name` is checked first, then `English name`.
    - If several rows share the title, the most popular one (most `Members`)
      is used and a warning is shown.
    - If nothing matches, AnimeNotFoundError is raised with suggestions.
    """
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Please enter a non-empty anime title.")

    query = title.strip().lower()

    for column in title_columns:
        if column not in anime_df.columns:
            continue
        cleaned = anime_df[column].astype("object").str.strip().str.lower()
        mask = ((cleaned == query) & (anime_df[column] != "UNKNOWN")).to_numpy()
        positions = np.flatnonzero(mask)

        if len(positions) == 1:
            return int(positions[0])

        if len(positions) > 1:
            if "Members" in anime_df.columns:
                members = anime_df["Members"].to_numpy()[positions]
                best = int(positions[np.argmax(members)])
            else:
                best = int(positions[0])
            warnings.warn(
                f"'{title}' matches {len(positions)} anime in '{column}'. "
                f"Using the most popular one: {anime_df['Name'].iloc[best]!r}."
            )
            return best

    candidates = {}
    for column in title_columns:
        if column not in anime_df.columns:
            continue
        for value in anime_df[column].dropna().unique():
            if value != "UNKNOWN":
                candidates[str(value).strip().lower()] = str(value)
    close = get_close_matches(query, list(candidates), n=5, cutoff=0.6)
    suggestions = [candidates[c] for c in close]

    message = f"No anime found with the title '{title}'."
    if suggestions:
        message += f" Did you mean: {suggestions}?"
    raise AnimeNotFoundError(message)


def recommend_by_genre(
    title: str,
    anime_df: pd.DataFrame,
    genre_matrix: np.ndarray,
    n: int = 5,
    output_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Genre-only baseline using multi-hot genre vectors and cosine similarity."""
    genre_float = _as_float_genre_matrix(genre_matrix)
    if genre_float.shape[0] != len(anime_df):
        raise ValueError(
            f"genre_matrix has {genre_float.shape[0]} rows but anime_df has "
            f"{len(anime_df)} rows -- they must line up one-to-one."
        )
    if output_columns is None:
        output_columns = DEFAULT_OUTPUT_COLUMNS

    query_pos = find_anime(title, anime_df)

    similarities = cosine_similarity(
        genre_float[query_pos : query_pos + 1], genre_float
    ).ravel()
    assert np.isfinite(similarities).all(), "Non-finite genre similarity scores."

    similarities = similarities.round(6)
    similarities[query_pos] = -1.0

    top_positions = np.argsort(-similarities, kind="stable")[:n]

    recommendations = anime_df.iloc[top_positions][output_columns].copy()
    recommendations["Similarity"] = similarities[top_positions].round(4)
    return recommendations.reset_index(drop=True)


def recommend_by_synopsis(
    title: str,
    anime_df: pd.DataFrame,
    synopsis_matrix,
    n: int = 5,
    output_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Synopsis-only baseline using TF-IDF vectors and cosine similarity."""
    if synopsis_matrix.shape[0] != len(anime_df):
        raise ValueError(
            f"synopsis_matrix has {synopsis_matrix.shape[0]} rows but anime_df has "
            f"{len(anime_df)} rows -- they must line up one-to-one."
        )
    if output_columns is None:
        output_columns = DEFAULT_OUTPUT_COLUMNS

    query_pos = find_anime(title, anime_df)

    similarities = cosine_similarity(
        synopsis_matrix[query_pos], synopsis_matrix
    ).ravel()
    assert np.isfinite(similarities).all(), "Non-finite synopsis similarity scores."

    similarities = similarities.round(6)
    similarities[query_pos] = -1.0

    top_positions = np.argsort(-similarities, kind="stable")[:n]

    recommendations = anime_df.iloc[top_positions][output_columns].copy()
    recommendations["Similarity"] = similarities[top_positions].round(4)
    return recommendations.reset_index(drop=True)


def build_combined_artifacts(
    anime_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, np.ndarray, object, MultiLabelBinarizer, TfidfVectorizer]:
    """
    Build a row-aligned dataset and feature matrices for the V1 combined model.

    Row i corresponds to the same anime across `combined_df`, `genre_matrix`,
    and `synopsis_matrix`.
    """
    combined_df = (
        anime_df.dropna(subset=["Genres", "Synopsis"]).copy().reset_index(drop=True)
    )
    genre_lists = combined_df["Genres"].str.split(", ")

    genre_encoder = MultiLabelBinarizer()
    genre_matrix = genre_encoder.fit_transform(genre_lists).astype(np.float64)

    synopsis_vectorizer = TfidfVectorizer(stop_words="english")
    synopsis_matrix = synopsis_vectorizer.fit_transform(combined_df["Synopsis"])

    return (
        combined_df,
        genre_matrix,
        synopsis_matrix,
        genre_encoder,
        synopsis_vectorizer,
    )


def recommend_combined(
    title: str,
    alpha: float = 0.25,
    n: int = 5,
    combined_df: Optional[pd.DataFrame] = None,
    genre_matrix: Optional[np.ndarray] = None,
    synopsis_matrix=None,
    raise_on_not_found: bool = False,
) -> pd.DataFrame:
    """
    Final V1 late-fusion content-based recommender.

    Combined Similarity = alpha * Genre Similarity + (1 - alpha) * Synopsis Similarity
    Default `alpha=0.25` is a heuristic V1 choice from qualitative testing.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0.0 and 1.0.")
    if combined_df is None or genre_matrix is None or synopsis_matrix is None:
        raise ValueError(
            "Provide aligned `combined_df`, `genre_matrix`, and `synopsis_matrix` "
            "(or build them with `build_combined_artifacts`)."
        )

    genre_float = _as_float_genre_matrix(genre_matrix)
    if not (len(combined_df) == genre_float.shape[0] == synopsis_matrix.shape[0]):
        raise ValueError("combined_df, genre_matrix, and synopsis_matrix must align.")

    try:
        query_pos = find_anime(title, combined_df)
    except AnimeNotFoundError as exc:
        if raise_on_not_found:
            raise
        warnings.warn(str(exc))
        return pd.DataFrame(columns=COMBINED_OUTPUT_COLUMNS)

    genre_scores = cosine_similarity(
        genre_float[query_pos : query_pos + 1], genre_float
    ).ravel()
    synopsis_scores = cosine_similarity(
        synopsis_matrix[query_pos], synopsis_matrix
    ).ravel()

    assert np.isfinite(genre_scores).all(), "Non-finite genre similarity scores."
    assert np.isfinite(synopsis_scores).all(), "Non-finite synopsis similarity scores."

    combined_scores = alpha * genre_scores + (1.0 - alpha) * synopsis_scores
    assert np.isfinite(combined_scores).all(), "Non-finite combined similarity scores."

    ranking_scores = combined_scores.copy()
    ranking_scores[query_pos] = -1.0

    top_positions = np.argsort(-ranking_scores, kind="stable")[:n]

    results = combined_df.iloc[top_positions][
        ["Name", "Genres", "Rating", "Image URL"]
    ].copy()
    results["Genre Similarity"] = genre_scores[top_positions]
    results["Synopsis Similarity"] = synopsis_scores[top_positions]
    results["Combined Similarity"] = combined_scores[top_positions]
    return results.reset_index(drop=True)
