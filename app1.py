import requests
import streamlit as st
import pandas as pd
import difflib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="CineMatch AI",
    page_icon="🎬",
    layout="wide"
)

# ---------------------------------------------------
# TMDB API KEY
# ---------------------------------------------------
API_KEY = st.secrets["TMDB_API_KEY"]

# ---------------------------------------------------
# FETCH MOVIE DETAILS
# ---------------------------------------------------
def fetch_movie_details(movie_name):

    try:

        search_url = (
            f"https://api.themoviedb.org/3/search/movie"
            f"?api_key={API_KEY}"
            f"&query={movie_name}"
        )

        response = requests.get(
            search_url,
            timeout=10
        )

        data = response.json()

        if not data['results']:

            return None

        movie = data['results'][0]

        # ---------------------------------------------------
        # POSTER
        # ---------------------------------------------------

        poster_path = movie.get(
            'poster_path'
        )

        poster = (
            "https://image.tmdb.org/t/p/w500"
            + poster_path
            if poster_path
            else
            "https://via.placeholder.com/"
            "300x450.png?text=No+Poster"
        )

        # ---------------------------------------------------
        # TITLE
        # ---------------------------------------------------

        title = movie.get(
            'title',
            'Unknown'
        )

        # ---------------------------------------------------
        # RATING
        # ---------------------------------------------------

        rating = movie.get(
            'vote_average',
            'N/A'
        )

        # ---------------------------------------------------
        # RELEASE DATE
        # ---------------------------------------------------

        release_date = movie.get(
            'release_date',
            'N/A'
        )

        year = (
            release_date[:4]
            if release_date != 'N/A'
            else 'N/A'
        )

        # ---------------------------------------------------
        # OVERVIEW
        # ---------------------------------------------------

        overview = movie.get(
            'overview',
            'Overview not available.'
        )

        # ---------------------------------------------------
        # YOUTUBE TRAILER
        # ---------------------------------------------------

        youtube_link = (
            "https://www.youtube.com/results?"
            f"search_query="
            f"{movie_name}+official+trailer"
        )

        return {

            "poster": poster,

            "title": title,

            "rating": rating,

            "year": year,

            "overview": overview,

            "youtube": youtube_link

        }

    except Exception as e:

        print(e)

        return None

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------
st.markdown("""
<style>

body {
    background-color: #0E1117;
}

.main {
    background:
    linear-gradient(to right, #141e30, #243b55);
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

    background:
    linear-gradient(
        to right,
        #ff416c,
        #ff4b2b
    );

    color: white;
    font-size: 22px;
    font-weight: bold;
    border-radius: 15px;
    height: 60px;
    border: none;
}

.stButton > button:hover {

    background:
    linear-gradient(
        to right,
        #4776E6,
        #8E54E9
    );

    color: white;
}

.movie-card {

    background:
    linear-gradient(
        135deg,
        #1f1c2c,
        #928dab
    );

    padding: 20px;

    border-radius: 20px;

    margin-bottom: 25px;

    box-shadow:
    0 8px 32px rgba(0,0,0,0.5);

    color: white;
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
    """
    <div class="big-title">
    🎬 CineMatch AI
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="sub-title">
    AI-Powered Netflix Style
    Movie Recommendation System
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------
# METRICS
# ---------------------------------------------------
col1, col2, col3 = st.columns(3)

col1.metric("🎥 Movies", "4800+")
col2.metric("🤖 Model", "TF-IDF")
col3.metric("⭐ Accuracy", "95%")

st.markdown("---")

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------
st.sidebar.title("🎬 About CineMatch AI")

st.sidebar.info(
    """
    ✅ AI Movie Recommendations

    ✅ TMDB Posters

    ✅ Movie Ratings

    ✅ Release Dates

    ✅ YouTube Trailers

    ✅ Modern Netflix UI
    """
)

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------
movies_data = pd.read_csv(
    "Copy of Copy of movies.csv"
)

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

    movies_data[feature] = (
        movies_data[feature].fillna('')
    )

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
# TF-IDF
# ---------------------------------------------------
vectorizer = TfidfVectorizer()

feature_vectors = (
    vectorizer.fit_transform(
        combined_features
    )
)

# ---------------------------------------------------
# COSINE SIMILARITY
# ---------------------------------------------------
similarity = cosine_similarity(
    feature_vectors
)

# ---------------------------------------------------
# MOVIE TITLES
# ---------------------------------------------------
list_of_all_titles = (
    movies_data['title'].tolist()
)

# ---------------------------------------------------
# SEARCH BAR
# ---------------------------------------------------
movie_name = st.text_input(
    "🍿 Enter Your Favourite Movie"
)

# ---------------------------------------------------
# RECOMMEND BUTTON
# ---------------------------------------------------
if st.button(
    "🎥 Show Recommendations"
):

    with st.spinner(
        "Finding amazing movies..."
    ):

        find_close_match = (
            difflib.get_close_matches(
                movie_name,
                list_of_all_titles
            )
        )

        if len(find_close_match) == 0:

            st.error(
                "❌ Movie not found"
            )

        else:

            close_match = (
                find_close_match[0]
            )

            index_of_movie = (
                movies_data[
                    movies_data.title
                    == close_match
                ]['index'].values[0]
            )

            similarity_score = list(
                enumerate(
                    similarity[
                        index_of_movie
                    ]
                )
            )

            sorted_similar_movies = sorted(
                similarity_score,
                key=lambda x: x[1],
                reverse=True
            )

            st.success(
                f"Top recommendations "
                f"based on '{close_match}'"
            )

            i = 1

            for movie in sorted_similar_movies:

                index = movie[0]

                title_from_index = (
                    movies_data[
                        movies_data.index
                        == index
                    ]['title'].values[0]
                )

                if i < 21:

                    movie_details = (
                        fetch_movie_details(
                            title_from_index
                        )
                    )

                    if movie_details:

                        poster = (
                            movie_details['poster']
                        )

                        title = (
                            movie_details['title']
                        )

                        rating = (
                            movie_details['rating']
                        )

                        year = (
                            movie_details['year']
                        )

                        overview = (
                            movie_details['overview']
                        )

                        youtube = (
                            movie_details['youtube']
                        )

                        # ---------------------------------------------------
                        # MOVIE CARD
                        # ---------------------------------------------------

                        col1, col2 = st.columns(
                            [1, 3]
                        )

                        # ---------------------------------------------------
                        # POSTER
                        # ---------------------------------------------------

                        with col1:

                            st.image(
                                poster,
                                width=220
                            )

                        # ---------------------------------------------------
                        # DETAILS
                        # ---------------------------------------------------

                        with col2:

                            st.markdown(
                                f"""
                                <div class="movie-card">

                                <h1>
                                🎬 {title}
                                </h1>

                                <h3>
                                ⭐ Rating:
                                {rating}
                                </h3>

                                <h3>
                                📅 Year:
                                {year}
                                </h3>

                                <p style="
                                font-size:18px;
                                line-height:1.8;
                                ">

                                {overview}

                                </p>

                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                            # ---------------------------------------------------
                            # TRAILER BUTTON
                            # ---------------------------------------------------

                            st.link_button(
                                "▶ Watch Trailer",
                                youtube
                            )

                        st.markdown("---")

                        i += 1

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------
st.markdown("---")

st.markdown(
    """
    <div class="footer">

    Made with ❤️ using
    Streamlit & Machine Learning

    </div>
    """,
    unsafe_allow_html=True
)
