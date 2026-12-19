# Anime Recommendation System

## Status: V1 Content-Based Recommender COMPLETE

V1 is a **content-based** anime recommendation system. Given an anime title as input, it returns the top-N most similar anime based on item metadata and text—not collaborative user ratings.

- **Input:** Anime title (matched case-insensitively via `Name` / `English name`)
- **Output:** Top-N recommendations with `Name`, `Genres`, `Rating`, `Genre Similarity`, `Synopsis Similarity`, and `Combined Similarity`
- **Feature representations:**
  - Genres: comma-separated labels encoded with `MultiLabelBinarizer` (multi-hot vectors, cast to `float64` for cosine similarity)
  - Synopses: `TfidfVectorizer(stop_words="english")` (lexical bag-of-words TF-IDF weights)
- **Similarity & fusion:** Cosine similarity on each signal separately, combined via late fusion:
  `Combined Similarity = alpha * Genre Similarity + (1 - alpha) * Synopsis Similarity`
- **V1 weight decision:** `alpha = 0.25` (25% genre, 75% synopsis). This is a **heuristic V1 choice** based on qualitative sensitivity testing (`0, 0.25, 0.50, 0.75, 1.0`), not a mathematically or empirically optimal weight.

## Project Structure

```text
anime-recommendation-system/
├── data/                        # datasets (not tracked by Git)
├── notebooks/
│   ├── 01_eda.ipynb             # raw dataset exploration
│   ├── 02_data_cleaning.ipynb   # raw CSV -> data/cleaned_anime.csv
│   └── 03_content_based.ipynb   # V1 experiments, alpha sensitivity, and findings
├── src/
│   └── recommender.py           # title lookup, baselines, and recommend_combined()
├── README.md
├── requirements.txt
└── .gitignore
```

## Basic Usage

```python
import sys
import pandas as pd

sys.path.append("src")
from recommender import build_combined_artifacts, recommend_combined

df = pd.read_csv("data/cleaned_anime.csv")
combined_df, genre_matrix, synopsis_matrix, _, _ = build_combined_artifacts(df)

recs = recommend_combined(
    "Death Note",
    alpha=0.25,
    n=5,
    combined_df=combined_df,
    genre_matrix=genre_matrix,
    synopsis_matrix=synopsis_matrix,
)
print(recs)
```

## Known Limitations (V1)

- **Franchise dominance:** Sequels, movies, OVAs, and recaps (for example, *Bleach* entries) naturally share genres and synopsis vocabulary and can crowd out discovery.
- **No semantic understanding:** TF-IDF measures lexical overlap, not meaning; coincidental shared words (such as `"light"`) can inflate similarity.
- **Coarse genre signal & ties:** ~19,976 anime with genres/synopses collapse into ~1,005 distinct genre vectors (~21 labels), producing ties and larger score spreads than TF-IDF.
- **Score-scale mismatch in late fusion:** Equal numerical weights do not guarantee equal practical influence because genre and synopsis similarity distributions differ.
- **Missing/placeholder coverage:** Titles missing genres or synopses (including `"No description available for this anime."`) are excluded from the aligned V1 set or match other placeholders.
- **Scope boundaries:** V1 does **not** provide collaborative personalization, semantic embeddings, optimal ranking performance, production readiness, or a solved cold-start problem.

## Next Milestone

Build a **testable prototype** on top of the V1 `recommend_combined()` interface (no new ML models, collaborative filtering, or deployment work required for V1).
