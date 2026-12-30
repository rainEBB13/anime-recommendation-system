# Anime Recommendation System

A content-based anime recommendation system that takes an anime you like and recommends five similar titles using genre and synopsis information.

## Live Demo

**[Try the Anime Recommendation System →](https://rainebb13-anime-recommendation-system-app-zjrfvv.streamlit.app/)**

Choose an anime you like and the system will return five recommendations with cover art, ratings, genres, and similarity scores.

![Anime Recommendation System Demo](assets/demo.png)

## Overview

The goal of this project was to build and deploy a recommendation system while exploring how different representations of anime content affect recommendation quality.

V1 is a **content-based recommender**. It does not use collaborative user-rating histories. Instead, recommendations are generated from two independent signals:

- Genre similarity
- Synopsis similarity

These signals are calculated separately and combined using a weighted late-fusion approach.

### Input

An anime title.

### Output

The top five recommendations, including:

- Anime title
- Cover image
- Genres
- Rating
- Genre similarity
- Synopsis similarity
- Combined similarity

## How It Works

### 1. Genre Representation

Anime genres are represented using multi-hot encoding with scikit-learn's `MultiLabelBinarizer`.

For example, an anime containing Action and Sci-Fi might conceptually be represented as:

```text
Action  Adventure  Comedy  Sci-Fi
  1         0         0       1
```

Each anime therefore becomes a numerical genre vector.

Cosine similarity is used to compare these vectors and measure how closely two anime align in genre.

### 2. Synopsis Representation

Anime synopses are converted into numerical vectors using:

```python
TfidfVectorizer(stop_words="english")
```

TF-IDF gives greater importance to words that are informative within a synopsis while reducing the influence of words that appear frequently across many documents.

Cosine similarity is then used to compare synopsis TF-IDF vectors.

This measures **lexical similarity**, not true semantic understanding.

### 3. Aligning the Two Signals

The genre and synopsis representations must refer to the same anime in the same row positions.

The combined dataset is therefore created using anime that contain both genre and synopsis information:

```python
combined_df = (
    df.dropna(subset=["Genres", "Synopsis"])
      .copy()
      .reset_index(drop=True)
)
```

This preserves an important invariant:

> Row `i` represents the same anime in the DataFrame, genre matrix, synopsis matrix, and similarity-score arrays.

The final aligned dataset contains approximately **19,976 anime**.

### 4. Late Fusion

Genre and synopsis similarities are calculated independently.

The final V1 recommendation score is:

```text
Combined Similarity =
0.25 × Genre Similarity
+
0.75 × Synopsis Similarity
```

The model therefore gives:

- 25% weight to genre similarity
- 75% weight to synopsis similarity

The value `alpha = 0.25` was selected as a **heuristic V1 choice** after qualitative sensitivity testing across:

```text
alpha = 0
alpha = 0.25
alpha = 0.50
alpha = 0.75
alpha = 1.00
```

It should not be interpreted as a mathematically or empirically optimal parameter.

## Why Combine Genre and Synopsis?

The first version of the recommender used only genre similarity.

This exposed an important limitation: anime with identical genre labels could receive a cosine similarity of `1.0` despite having substantially different stories.

A second experiment used only TF-IDF synopsis similarity.

This captured more detailed textual information but sometimes recommended anime because of coincidental vocabulary overlap.

The combined model treats genre and synopsis similarity as two independent signals:

```text
                       Anime
                         |
              +----------+----------+
              |                     |
           Genres                Synopsis
              |                     |
       Multi-hot encoding           TF-IDF
              |                     |
       Cosine similarity     Cosine similarity
              |                     |
              +----------+----------+
                         |
                  Weighted fusion
                         |
                       Rank
                         |
                Top recommendations
```

The goal is to balance broad categorical similarity with more detailed story-related information.

## Sensitivity Analysis

A 50/50 numerical weighting did not necessarily create equal practical influence.

Genre cosine similarities generally had a larger score distribution than synopsis TF-IDF similarities.

This meant genre could dominate the rankings even when both signals received equal numerical weights.

Testing several values of `alpha` helped reveal how recommendation behavior changed as more influence was assigned to either signal.

This experiment motivated the V1 choice of `alpha = 0.25`.

## Known Limitations

### Franchise Dominance

Sequels, movies, recaps, specials, and other entries from the same franchise can dominate recommendations.

For example, entering *One Piece* can produce other *One Piece* entries because they naturally have highly similar genres and synopsis vocabulary.

This behavior is mathematically reasonable but may reduce recommendation diversity.

### TF-IDF Is Not Semantic Understanding

TF-IDF measures vocabulary overlap.

Two synopses can describe similar ideas using completely different words and therefore receive relatively low similarity.

Future versions could investigate semantic text embeddings.

### Missing Genre Coverage

Anime without genre information are excluded from the combined model because both genre and synopsis signals are required.

This reduces the catalog from roughly 24,905 titles to approximately 19,976 titles.

### Heuristic Weighting

The 25/75 weighting was selected through qualitative sensitivity testing rather than a labeled recommendation benchmark.

It should not be interpreted as an optimal weighting.

### No Collaborative Personalization

V1 uses anime metadata rather than individual user histories.

The model therefore answers:

> "What anime are similar to this anime?"

rather than:

> "What anime will this particular user personally enjoy?"

## Project Structure

```text
anime-recommendation-system/
|
├── app.py
│   └── Streamlit web application
|
├── assets/
│   └── demo.png
|
├── data/
│   ├── anime-dataset-2023.csv
│   └── cleaned_anime.csv
|
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_data_cleaning.ipynb
│   └── 03_content_based.ipynb
|
├── src/
│   └── recommender.py
|
├── requirements.txt
├── .gitignore
└── README.md
```

## Notebook Workflow

### `01_eda.ipynb`

Exploratory data analysis of the anime dataset, including:

- dataset structure
- missing values
- column types
- anime metadata
- initial data-quality observations

### `02_data_cleaning.ipynb`

Prepares the dataset for modeling, including:

- converting `"UNKNOWN"` values into missing values
- converting ratings to numeric values
- preparing genre information
- cleaning relevant metadata
- exporting `cleaned_anime.csv`

### `03_content_based.ipynb`

Documents the modeling process:

1. Genre-only baseline
2. Genre limitations
3. Synopsis TF-IDF baseline
4. TF-IDF limitations
5. Motivation for combining signals
6. Dataset alignment
7. Combined late-fusion model
8. Alpha sensitivity analysis
9. V1 model decision
10. Representative recommendation tests
11. Known limitations

## Running the Project Locally

Clone the repository:

```bash
git clone https://github.com/rainEBB13/anime-recommendation-system.git
cd anime-recommendation-system
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- TF-IDF
- MultiLabelBinarizer
- Cosine similarity
- Streamlit
- Git / GitHub

## Future Work

Potential V2 improvements include:

- collaborative filtering using user-rating data
- hybrid content + collaborative recommendation
- quantitative ranking evaluation
- semantic text embeddings
- franchise-aware filtering or reranking
- recommendation diversity controls
- improved cold-start strategies
- user preference profiles

## Status

**V1 is complete and deployed.**

The current system provides an end-to-end pipeline from data exploration and preprocessing through feature engineering, recommendation modeling, sensitivity analysis, reusable inference logic, and a deployed interactive application.

**[Try the live demo →](https://rainebb13-anime-recommendation-system-app-zjrfvv.streamlit.app/)**