"""Turn the cleaned tables into numbers the models can use."""

import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer


def build_user_item_matrix(ratings, movie_ids):
    """Make a table with one row per user and one column per movie.

    It is stored as a sparse matrix, which keeps only the filled cells,
    because about 98% of the table is empty.
    """
    users = pd.Index(sorted(ratings["userId"].unique()))
    movies = pd.Index(movie_ids)

    rows = users.get_indexer(ratings["userId"])
    columns = movies.get_indexer(ratings["movieId"])
    return csr_matrix(
        (ratings["rating"], (rows, columns)), shape=(len(users), len(movies))
    )


def build_genre_features(movies):
    """Turn each movie's genres into TF-IDF numbers.

    Rare genres get more weight than common ones such as Drama.
    """
    # Split on spaces only, so "Sci-Fi" stays one word
    vectorizer = TfidfVectorizer(token_pattern=r"[^ ]+")
    features = vectorizer.fit_transform(movies["genres"])
    return vectorizer, features
