import pandas as pd
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st


## Part 1: Data Preprocessing
## Task 1: Load and understand Dataset

# 1. Load Dataset
df = pd.read_csv("data/top_1000_popular_movies_tmdb.csv", engine="python")

# 2. Dataset Shape
print("\n========== DATASET SHAPE ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 3. Column Names
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# 4. First 5 Rows
print("\n========== FIRST 5 ROWS ==========")
print(df.head())

# 5. Dataset Information
print("\n========== DATASET INFORMATION ==========")
df.info()

# 6. Statistical Summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all"))

# 7. Missing Values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())    

# 8. Duplicate Records
print("\n========== DUPLICATE RECORDS ==========")
print("Total Duplicates:", df.duplicated().sum())


# 9. Data Types
print("\n========== DATA TYPES ==========")
print(df.dtypes)


# 10. Identify Text Columns
print("\n========== TEXT COLUMNS ==========")

text_columns = df.select_dtypes(include=["object"]).columns.tolist()

print(text_columns)


# 11. Identify Columns Used for Recommendations
print("\n========== RECOMMENDATION TEXT COLUMNS ==========")

recommendation_columns = [
    "genres",
    "overview",
    "tagline"
]

print(recommendation_columns)



## Task 2: Text Preprocessing for Recommandation
def preprocess_text(text):

    # Handle missing values
    if pd.isna(text):
        return ""

    # 1. Convert text to lowercase
    text = text.lower()

    # 2. Remove punctuation and special characters
    text = re.sub(r"(?<=[a-zA-Z])[-'](?=[a-zA-Z])", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # 3. Remove stopwords
    words = text.split()

    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    return " ".join(words)


# Columns used for recommendations
recommendation_columns = [
    "genres",
    "overview",
    "tagline"
]

# Apply text preprocessing
for column in recommendation_columns:

    df[column + "_clean"] = df[column].apply(preprocess_text)


# Display original and cleaned text
print("\n========== TEXT PREPROCESSING RESULTS ==========")

for column in recommendation_columns:

    print(f"\nOriginal {column}:")
    print(df[column].iloc[0])
    
    print(f"\nCleaned {column}:")
    print(df[column + "_clean"].iloc[0])
    
    
    
    
## Part 2: Text Vectorization
## Task 3: Vectorization using TD-IDF


# Combine cleaned text columns
df["combined_features"] = (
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
tfidf_matrix = tfidf.fit_transform(df["combined_features"])

# Display TF-IDF matrix shape
print("\n========== TF-IDF MATRIX SHAPE ==========")
print(tfidf_matrix.shape)

## Task 4: Similarity Computation

# Calculate cosine similarity between all movies
similarity_matrix = cosine_similarity(
    tfidf_matrix,
    dense_output=False
)

# Display similarity matrix shape
print("\n========== SIMILARITY MATRIX SHAPE ==========")
print(similarity_matrix.shape)



## Part 3: Recommandation Logic
## Task 5: Build Recommandation Function


def recommend(item_name, top_n=5):

    # 1. Find index of the selected movie
    movie_index = df[
        df["title"].str.lower() == item_name.lower()
    ].index

    if len(movie_index) == 0:
        print("Movie not found!")
        return

    movie_index = movie_index[0]

    # 2. Get similarity scores
    similarity_scores = similarity_matrix[movie_index].toarray().flatten()

    # 3. Sort similarity scores in descending order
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
    
    
    # Test with at least 3 different movies

print("\n========== RECOMMENDATION TESTING ==========")

test_movies = df["title"].dropna().drop_duplicates().head(3)

for movie in test_movies:
    print(f"\nRecommendations for: {movie}")

    result = recommend(movie, top_n=5)

    print(result)
    
    
    
 ##  Part 4: Simple App Interface
 ## Task 6: Build UI using Streamlit
 
 
 # ==========================================
# STREAMLIT UI
# ==========================================

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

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