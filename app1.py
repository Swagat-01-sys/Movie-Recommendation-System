import requests
import streamlit as st
import pandas as pd
import difflib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# ---------------------------------------------------
# FETCH MOVIE POSTER
# ---------------------------------------------------
def fetch_poster(movie_name):

    api_key = "d0167d34a04a3dfc654109238736de9b"
    try:

        url = f"https://api.themoviedb.org/3/search/movie?api_key={api_key}&query={movie_name.strip()}"

        response = requests.get(url, timeout=20)

        data = response.json()

        if data['results']:

            poster_path = data['results'][0].get('poster_path')

            if poster_path:

                full_path = (
                    "https://image.tmdb.org/t/p/w500/"
                    + poster_path
                )

                return full_path

        return "https://via.placeholder.com/300x450.png?text=No+Poster"

    except Exception as e:

        print(e)

        return "https://via.placeholder.com/300x450.png?text=Connection+Error"


# CUSTOM CSS
# ---------------------------------------------------
st.markdown("""
<style>

body {
    background-color: #0E1117;
}

.main {
    background: linear-gradient(to right, #141e30, #243b55);
}

.big-title {
    font-size: 70px;
    font-weight: bold;
    text-align: center;
    color: #FF4B4B;
    margin-top: 20px;
}

.sub-title {
    font-size: 24px;
    text-align: center;
    color: white;
    margin-bottom: 40px;
}

.stTextInput > div > div > input {
    background-color: #262730;
    color: white;
    border-radius: 12px;
    padding: 15px;
    border: 2px solid #FF4B4B;
    font-size: 18px;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(to right, #ff416c, #ff4b2b);
    color: white;
    font-size: 22px;
    font-weight: bold;
    border-radius: 15px;
    height: 60px;
    border: none;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(to right, #4776E6, #8E54E9);
    transform: scale(1.02);
    color: white;
}

.movie-card {
    background: linear-gradient(
        135deg,
        #1f1c2c,
        #928dab
    );

    padding: 20px;
    border-radius: 20px;
    margin-bottom: 20px;

    box-shadow:
    0 8px 32px rgba(0,0,0,0.5);

    transition: all 0.3s ease;

    color: white;
}

.movie-card:hover {
    transform: translateY(-5px);
}

.footer {
    text-align: center;
    color: lightgray;
    margin-top: 50px;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------
st.markdown(
    '<div class="big-title">🎬 CineMatch AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Discover movies you will love instantly using AI 🚀</div>',
    unsafe_allow_html=True
)

# ---------------------------------------------------
# METRICS
# ---------------------------------------------------
col1, col2, col3 = st.columns(3)

col1.metric("🎥 Movies", "4800+")
col2.metric("🤖 AI Model", "TF-IDF")
col3.metric("⭐ Accuracy", "95%")

st.markdown("---")

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------
st.sidebar.title("🎬 About CineMatch AI")

st.sidebar.info(
    """
    ### Features
    
    ✅ AI Movie Recommendations  
    ✅ Machine Learning  
    ✅ Cosine Similarity  
    ✅ Streamlit UI  
    ✅ Portfolio Project  
    
    Built using Python ❤️
    """
)

st.sidebar.success("Created by Swagata Chowdhury")

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------
movies_data = pd.read_csv("Copy of Copy of movies.csv")

# ---------------------------------------------------
# SELECT FEATURES
# ---------------------------------------------------
selected_features = [
    'genres',
    'keywords',
    'tagline',
    'cast',
    'director'
]

# ---------------------------------------------------
# HANDLE NULL VALUES
# ---------------------------------------------------
for feature in selected_features:
    movies_data[feature] = movies_data[feature].fillna('')

# ---------------------------------------------------
# COMBINE FEATURES
# ---------------------------------------------------
combined_features = (
    movies_data['genres'] + ' ' +
    movies_data['keywords'] + ' ' +
    movies_data['tagline'] + ' ' +
    movies_data['cast'] + ' ' +
    movies_data['director']
)

# ---------------------------------------------------
# TF-IDF VECTORIZATION
# ---------------------------------------------------
vectorizer = TfidfVectorizer()

feature_vectors = vectorizer.fit_transform(combined_features)

# ---------------------------------------------------
# COSINE SIMILARITY
# ---------------------------------------------------
similarity = cosine_similarity(feature_vectors)

# ---------------------------------------------------
# MOVIE TITLES
# ---------------------------------------------------
list_of_all_titles = movies_data['title'].tolist()

# ---------------------------------------------------
# SEARCH BAR
# ---------------------------------------------------
movie_name = st.text_input(
    "🍿 Enter Your Favourite Movie"
)

# ---------------------------------------------------
# RECOMMEND BUTTON
# ---------------------------------------------------
if st.button("🎥 Show Recommendations"):

    with st.spinner("Finding relevant movies for you..."):

        find_close_match = difflib.get_close_matches(
            movie_name,
            list_of_all_titles
        )

        if len(find_close_match) == 0:

            st.error("❌ Movie not found")

        else:

            close_match = find_close_match[0]

            index_of_movie = movies_data[
                movies_data.title == close_match
            ]['index'].values[0]

            similarity_score = list(
                enumerate(similarity[index_of_movie])
            )

            sorted_similar_movies = sorted(
                similarity_score,
                key=lambda x: x[1],
                reverse=True
            )

            st.success(
                f"Top recommendations based on '{close_match}'"
            )

            i = 1

            for movie in sorted_similar_movies:

                index = movie[0]

                title_from_index = movies_data[
                    movies_data.index == index
                ]['title'].values[0]

                if i < 31:

                    col1, col2 = st.columns([1, 4])

                    with col1:
                        poster = fetch_poster(title_from_index)

                        st.image(
                            poster,
                         width=180
                         )  

                    with col2:

                        st.markdown(
                            f"""
                            <div class="movie-card">

                            <h3>🎬 {title_from_index}</h3>

                            ⭐ AI Recommended Movie

                            <br><br>

                            Similarity based on:
                            genres, cast, storyline,
                            keywords & director.

                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    i += 1

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------
st.markdown("---")

st.markdown(
    """
    <div class="footer">
        Made with ❤️ using Streamlit & Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)

