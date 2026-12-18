# Anime Recommendation System

## Problem Statement

Given anime metadata and historical user ratings, recommend anime that a user is likely to watch next. We compare non-personalized, content-based, collaborative-filtering, and hybrid approaches using ranking-based evaluation metrics.

**Current goal:** a user enters an anime they like, and the system returns 5 anime it predicts they may like.

## Project Status

| # | Stage | Status |
|---|-------|--------|
| 1 | Exploratory data analysis | Done: `notebooks/01_eda.ipynb` |
| 2 | Data cleaning | Done: `notebooks/02_data_cleaning.ipynb` |
| 3 | Genre-only content-based baseline | Done: `notebooks/03_content_based.ipynb` |
| 4 | Synopsis / NLP content-based model | TF-IDF experiment done (in `03_content_based.ipynb`); combining with genre is the next hypothesis |
| 5 | Collaborative filtering | Planned |
| 6 | Matrix factorization | Planned |
| 7 | Hybrid recommender / cold-start analysis | Planned |
| 8 | Evaluation, prototype, README, deployment | Planned |

## Project Structure

```
anime-recommendation-system/
├── data/                       # datasets (not tracked by Git, see below)
├── notebooks/
│   ├── 01_eda.ipynb            # explore the raw data
│   ├── 02_data_cleaning.ipynb  # raw CSV -> data/cleaned_anime.csv
│   └── 03_content_based.ipynb  # genre-only cosine-similarity baseline
├── src/
│   └── recommender.py          # title lookup + top-N genre recommender
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run

1. Create a virtual environment and install the dependencies:
   ```
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   (`appnope` in `requirements.txt` is macOS-only; remove that line on Linux/Windows.)
2. Put the raw dataset at `data/anime-dataset-2023.csv`.
3. Open the notebooks in `notebooks/` and run them **in order** (01, 02, 03). Notebook 02 creates `data/cleaned_anime.csv`, which notebook 03 loads.

The notebooks use relative paths such as `../data/`, so launch Jupyter from the repository root or the `notebooks/` folder.

## Findings So Far

- Missing values in the raw data are stored as the text `"UNKNOWN"`, not as NaN (about 20% of anime have no genres, about 37% have no score).
- The genre-only baseline finds anime with overlapping genre labels, but ~20,000 anime share only ~1,000 distinct genre vectors. Many anime tie at similarity 1.0 despite having very different stories.
- A synopsis-only TF-IDF experiment captures story vocabulary, but it measures shared *words*, not meaning, and can be fooled by coincidental overlap (e.g. the word "light"). About 18% of anime also have only a placeholder synopsis.
- Next hypothesis: does combining genre similarity with synopsis similarity beat either signal alone?
