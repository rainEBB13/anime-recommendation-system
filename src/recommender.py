"""
Helper functions for the anime recommender.

Both content-based experiments live here: the genre-only baseline and the
synopsis TF-IDF experiment. The core ML steps -- splitting genres,
MultiLabelBinarizer, TfidfVectorizer, and cosine similarity -- are shown step by
step in notebooks/03_content_based.ipynb. This file only holds the small
reusable pieces: finding an anime by title, and returning the top-N most
similar anime for each experiment.

Note: written to run on Python 3.9+.
"""

import warnings
from difflib import get_close_matches
from typing import List, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Columns shown in the recommendation table (similarity is added to these).
DEFAULT_OUTPUT_COLUMNS = ["Name", "Genres", "Type", "Rating"]


class AnimeNotFoundError(ValueError):
    """Raised when a title can't be matched to any anime in the dataset."""


def find_anime(
    title: str,
    anime_df: pd.DataFrame,
    title_columns: Sequence[str] = ("Name", "English name"),
) -> int:
    """
    Return the row POSITION (0, 1, 2, ...) of `title` in `anime_df`.

    - Matching is exact but ignores upper/lower case and surrounding spaces.
    - `Name` is checked first, then `English name`.
    - If several rows share the title (e.g. "Naruto" and "Naruto (2023)" both
      have the English name "Naruto"), the most popular one (most `Members`)
      is used and a warning is shown.
    - If nothing matches, AnimeNotFoundError is raised with close-match
      suggestions, instead of an unclear IndexError.
    """
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Please enter a non-empty anime title.")

    query = title.strip().lower()

    for column in title_columns:
        cleaned = anime_df[column].astype("object").str.strip().str.lower()
        # "UNKNOWN" is a placeholder (not yet cleaned in 'English name'),
        # so it must never count as a real title.
        mask = ((cleaned == query) & (anime_df[column] != "UNKNOWN")).to_numpy()
        positions = np.flatnonzero(mask)

        if len(positions) == 1:
            return int(positions[0])

        if len(positions) > 1:
            members = anime_df["Members"].to_numpy()[positions]
            best = int(positions[np.argmax(members)])
            warnings.warn(
                f"'{title}' matches {len(positions)} anime in '{column}'. "
                f"Using the most popular one: {anime_df['Name'].iloc[best]!r}."
            )
            return best

    # No exact match -> suggest similar spellings.
    candidates = {}
    for column in title_columns:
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
    output_columns: List[str] = None,
) -> pd.DataFrame:
    """
    Genre-only baseline: return the `n` anime whose genre vectors have the
    highest cosine similarity to the anime called `title`.

    Parameters
    ----------
    title : str
        Anime the user likes (matched with `find_anime`).
    anime_df : DataFrame
        The anime to search, in the SAME row order as `genre_matrix`.
    genre_matrix : array of shape (len(anime_df), n_genres)
        Multi-hot genre matrix from MultiLabelBinarizer.
    n : int
        How many recommendations to return.

    Returns
    -------
    DataFrame with `output_columns` plus a `Similarity` column (0 to 1).
    """
    if genre_matrix.shape[0] != len(anime_df):
        raise ValueError(
            f"genre_matrix has {genre_matrix.shape[0]} rows but anime_df has "
            f"{len(anime_df)} rows -- they must line up one-to-one."
        )
    if output_columns is None:
        output_columns = DEFAULT_OUTPUT_COLUMNS

    query_pos = find_anime(title, anime_df)

    # Cosine similarity between the query's genre vector and EVERY anime.
    # Shape: (1, n_anime) -> flattened to (n_anime,)
    similarities = cosine_similarity(
        genre_matrix[query_pos : query_pos + 1], genre_matrix
    ).ravel()

    # Round away tiny floating-point noise (e.g. 0.9999999999999998 vs 1.0) so
    # that anime with identical genre vectors are treated as exact ties.
    similarities = similarities.round(6)

    # Never recommend the anime to itself.
    similarities[query_pos] = -1

    # Sort from most to least similar. kind="stable" keeps ties in their
    # original dataset order (so ties are broken arbitrarily, not by quality).
    top_positions = np.argsort(-similarities, kind="stable")[:n]

    recommendations = anime_df.iloc[top_positions][output_columns].copy()
    recommendations["Similarity"] = similarities[top_positions].round(4)
    return recommendations.reset_index(drop=True)


def recommend_by_synopsis(
    title: str,
    anime_df: pd.DataFrame,
    synopsis_matrix,
    n: int = 5,
    output_columns: List[str] = None,
) -> pd.DataFrame:
    """
    Synopsis-only experiment: return the `n` anime whose TF-IDF synopsis vectors
    have the highest cosine similarity to the anime called `title`.

    Works exactly like `recommend_by_genre`, but `synopsis_matrix` is the
    (sparse) TF-IDF matrix from TfidfVectorizer instead of the genre matrix.
    Genres are NOT used, so anime with missing genres can be queried and
    recommended.

    Parameters
    ----------
    title : str
        Anime the user likes (matched with `find_anime`).
    anime_df : DataFrame
        The anime to search, in the SAME row order as `synopsis_matrix`.
    synopsis_matrix : sparse matrix of shape (len(anime_df), vocabulary_size)
        TF-IDF matrix from `TfidfVectorizer.fit_transform`.
    n : int
        How many recommendations to return.

    Returns
    -------
    DataFrame with `output_columns` plus a `Similarity` column (0 to 1).
    """
    if synopsis_matrix.shape[0] != len(anime_df):
        raise ValueError(
            f"synopsis_matrix has {synopsis_matrix.shape[0]} rows but anime_df has "
            f"{len(anime_df)} rows -- they must line up one-to-one."
        )
    if output_columns is None:
        output_columns = DEFAULT_OUTPUT_COLUMNS

    query_pos = find_anime(title, anime_df)

    # Cosine similarity between the query's TF-IDF vector and EVERY anime.
    # Shape: (1, n_anime) -> flattened to (n_anime,)
    similarities = cosine_similarity(
        synopsis_matrix[query_pos], synopsis_matrix
    ).ravel()

    # Round away tiny floating-point noise so identical vectors are exact ties.
    similarities = similarities.round(6)

    # Never recommend the anime to itself.
    similarities[query_pos] = -1

    # Sort from most to least similar (ties keep their dataset order).
    top_positions = np.argsort(-similarities, kind="stable")[:n]

    recommendations = anime_df.iloc[top_positions][output_columns].copy()
    recommendations["Similarity"] = similarities[top_positions].round(4)
    return recommendations.reset_index(drop=True)

