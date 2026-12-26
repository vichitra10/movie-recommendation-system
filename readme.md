# Assignment 20: Building and Deploying a Recommendation System

**Name:** Vichitra Saini

## Tasks Completed

### Part 1: Data Preprocessing
- **Task 1:** Load and Understand Dataset
- **Task 2:** Text Preprocessing for Recommendation

### Part 2: Text Vectorization
- **Task 3:** Vectorization Using TF-IDF
- **Task 4:** Similarity Computation Using Cosine Similarity

### Part 3: Recommendation Logic
- **Task 5:** Build Recommendation Function

### Part 4: Simple App Interface
- **Task 6:** Build UI Using Streamlit

### Part 5: Version Control with Git and GitHub
- **Task 7:** Git and GitHub Setup
  - Initialize Git repository
  - Create `.gitignore`
  - Push project files to GitHub

### Part 6: Deployment on Render
- **Task 8:** Deploy Application on Render
- **Task 9:** Final Validation

## Technologies Used
- Python 3
- Pandas
- Scikit-learn
- Streamlit
- TF-IDF Vectorization
- Cosine Similarity
- Git and GitHub
- Render

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/vichitra10/movie-recommendation-system.git
cd movie-recommendation-system
```

### 2. Create and Activate Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

## Project Description

This project implements a content-based Movie Recommendation System using movie genres, overviews, and taglines.

Text data is preprocessed and converted into numerical features using TF-IDF vectorization. Cosine similarity is then used to measure similarity between movies and recommend the top five similar movies based on the selected movie.

A simple interactive interface is built using Streamlit, allowing users to select a movie and view its recommendations.

## GitHub Repository

(https://github.com/vichitra10/movie-recommendation-system)


## Deployment
https://movie-recommendation-system-1fda.onrender.com

The application was deployed on Render. The deployment encountered memory-limit issues during runtime, so successful live validation is still pending.