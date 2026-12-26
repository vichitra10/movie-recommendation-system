
import pandas as pd
import re
import streamlit as st

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)


# ==========================================
# TASK 2: TEXT PREPROCESSING
# ==========================================

def preprocess_text(text):

    # Handle missing values
    if pd.isna(text):
        return ""

    # Convert text to lowercase
    text = text.lower()

    # Remove internal hyphens and apostrophes
    text = re.sub(r"(?<=[a-zA-Z])[-'](?=[a-zA-Z])", "", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Remove stopwords
    words = text.split()

    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    return " ".join(words)


# ==========================================
# LOAD AND PROCESS DATA
# ==========================================

@st.cache_resource
def load_and_process_data():

    # Task 1: Load Dataset
    df = pd.read_csv(
        "data/top_1000_popular_movies_tmdb.csv",
        engine="python"
    )

    # Columns used for recommendations
    recommendation_columns = [
        "genres",
        "overview",
        "tagline"
    ]

    # Task 2: Apply Text Preprocessing
    for column in recommendation_columns:
        df[column + "_clean"] = df[column].apply(preprocess_text)

    # Task 3: Combine cleaned text columns
    df["clean_text"] = (
        df["genres_clean"] + " " +
        df["overview_clean"] + " " +
        df["tagline_clean"]
    )

    # Initialize TF-IDF Vectorizer
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )

    # Convert text into numerical vectors
    tfidf_matrix = tfidf.fit_transform(df["clean_text"])

    return df, tfidf_matrix


# Load processed data
df, tfidf_matrix = load_and_process_data()


# ==========================================
# TASK 5: RECOMMENDATION FUNCTION
# ==========================================

def recommend(item_name, top_n=5):

    # Find index of the selected movie
    movie_index = df[
        df["title"].str.lower() == item_name.lower()
    ].index

    if len(movie_index) == 0:
        return None

    movie_index = movie_index[0]

    # Calculate similarity for the selected movie only
    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    # Sort similarity scores in descending order
    similar_movies = similarity_scores.argsort()[::-1]

    # Exclude the selected movie itself
    similar_movies = [
        index for index in similar_movies
        if index != movie_index
    ]

    # Get top N recommendations
    top_movies = similar_movies[:top_n]

    return df.iloc[top_movies][["title"]].assign(
        similarity_score=similarity_scores[top_movies]
    )


# ==========================================
# TASK 6: STREAMLIT USER INTERFACE
# ==========================================

st.title("🎬 Movie Recommendation System")

st.write("Select a movie to discover similar movies.")

# Dropdown to select a movie
movie_list = sorted(df["title"].dropna().unique())

selected_movie = st.selectbox(
    "Select a Movie",
    movie_list
)

# Button to generate recommendations
if st.button("Get Recommendations"):

    st.subheader(f"Recommended Movies for: {selected_movie}")

    recommendations = recommend(selected_movie, top_n=5)

    if recommendations is not None:
        st.dataframe(
            recommendations,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.error("Movie not found!")
