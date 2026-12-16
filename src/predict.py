"""Load the saved model and make recommendations. The app uses only this file."""

import re

import joblib

from src.recommend import MODEL_PATH


def load_model(path=MODEL_PATH):
    """Read the saved model and the movie list."""
    if not path.exists():
        raise FileNotFoundError("No saved model. Run: python -m src.recommend")
    return joblib.load(path)


def readable_title(title):
    """Turn "Matrix, The (1999)" into "The Matrix (1999)"."""
    return re.sub(r"^(.*), (The|A|An) (\(\d{4}\))$", r"\2 \1 \3", title)


def movie_details(model, movie_ids):
    """Title and genres for each movie ID, in the same order."""
    movies = model["movies"].set_index("movieId").loc[movie_ids]
    return [
        {"title": readable_title(title), "genres": genres.replace(" ", ", ")}
        for title, genres in zip(movies["title"], movies["genres"])
    ]


def check_movies(model, movie_ids):
    """Stop with a clear message if a movie ID is not in the data."""
    unknown = set(movie_ids) - set(model["movies"]["movieId"])
    if unknown:
        raise ValueError(f"Unknown movie ID: {sorted(unknown)}")


def popular_movies(model, n=10):
    """The most-rated movies, for a visitor who has not picked anything."""
    return model["popular"].recommend(liked=set(), seen=set(), n=n)


def top_picks(model, selected, n=10):
    """Movies that match everything the visitor picked."""
    check_movies(model, selected)
    # The visitor's picks count as both liked and already seen
    return model["item_based"].recommend(liked=set(selected), seen=set(selected), n=n)


def because_you_liked(model, movie, selected, n=5):
    """Movies similar to one pick. Empty if the movie has too few ratings."""
    check_movies(model, [movie])
    similar = model["item_based"].similar_to(movie, n + len(selected))
    return [other for other in similar if other not in selected][:n]
