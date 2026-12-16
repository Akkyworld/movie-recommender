"""The web app. Run from the project folder with:  streamlit run app/app.py"""

import sys
from pathlib import Path

import streamlit as st

# Streamlit starts in the app folder, so add the project folder to find src
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.predict import (  # noqa: E402
    because_you_liked,
    load_model,
    movie_details,
    popular_movies,
    top_picks,
)

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")

# Streamlit reruns this file after every click. The cache keeps the model in
# memory, so it is loaded only once.
get_model = st.cache_resource(load_model)


@st.cache_data
def get_movie_options():
    """Every movie ID with its readable title, most popular first."""
    model = get_model()
    ids = popular_movies(model, n=len(model["movies"]))
    return {i: movie["title"] for i, movie in zip(ids, movie_details(model, ids))}


def show_movies(model, movie_ids):
    """Print a numbered list of movies with their genres."""
    for number, movie in enumerate(movie_details(model, movie_ids), start=1):
        st.markdown(f"{number}. **{movie['title']}**  \n{movie['genres']}")


model = get_model()
options = get_movie_options()

st.title("Movie Recommender")
st.write("Pick a few movies you like and get 10 others you might enjoy.")

selected = st.multiselect(
    "Movies you like",
    options=list(options),
    format_func=options.get,
    placeholder="Type a movie title",
)

if not selected:
    st.subheader("Popular movies")
    show_movies(model, popular_movies(model))
else:
    similar = {movie: because_you_liked(model, movie, selected) for movie in selected}

    if any(similar.values()):
        st.subheader("Top picks for you")
    else:
        st.info("Your picks have too few ratings to compare, so here are popular movies.")
        st.subheader("Popular movies")
    show_movies(model, top_picks(model, selected))

    # Show at most three of these lists, for the latest picks that have results
    with_results = [movie for movie in selected if similar[movie]]
    for movie in with_results[-3:]:
        st.subheader(f"Because you liked {options[movie]}")
        show_movies(model, similar[movie])

st.divider()
st.caption(
    "Recommendations are based on ratings from the MovieLens ml-latest-small "
    "dataset by GroupLens (Harper and Konstan, 2015), collected up to 2018."
)
