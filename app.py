import pandas as pd
import streamlit as st

from src.recommender import (
    build_combined_artifacts,
    recommend_combined,
)

st.set_page_config(
    page_title="Anime Recommender",
    page_icon="🎬",
    layout="centered",
)

st.title("Anime Recommendation System")
st.write(
    "Choose an anime you like and get five recommendations "
    "based on genre and synopsis similarity."
)


@st.cache_data
def load_data():
    return pd.read_csv("data/cleaned_anime.csv")


@st.cache_resource
def build_model(df):
    return build_combined_artifacts(df)


df = load_data()

combined_df, genre_matrix, synopsis_matrix, _, _ = build_model(df)

titles = sorted(combined_df["Name"].dropna().unique())

selected_anime = st.selectbox(
    "Choose an anime",
    titles,
    index=None,
    placeholder="Search for an anime...",
)

if st.button("Get recommendations", type="primary"):
    if selected_anime is None:
        st.warning("Choose an anime first.")
    else:
        recommendations = recommend_combined(
            selected_anime,
            alpha=0.25,
            n=5,
            combined_df=combined_df,
            genre_matrix=genre_matrix,
            synopsis_matrix=synopsis_matrix,
        )

        st.subheader(f"Because you liked {selected_anime}")

        for rank, row in recommendations.iterrows():
            st.divider()

            image_col, info_col = st.columns([1, 3])

            with image_col:
                if pd.notna(row["Image URL"]):
                    st.image(
                        row["Image URL"],
                        use_container_width=True,
                    )

            with info_col:
                st.subheader(f"{rank + 1}. {row['Name']}")

                rating = (
                    f"{row['Rating']:.2f}"
                    if pd.notna(row["Rating"])
                    else "Not rated"
                )

                st.write(f"⭐ **Rating:** {rating}")
                st.write(f"🎭 **Genres:** {row['Genres']}")
                st.write(
                    f"🎯 **Match:** "
                    f"{row['Combined Similarity']:.1%}"
                )


st.caption(
    "V1 content-based recommender using genre similarity "
    "and TF-IDF synopsis similarity."
)