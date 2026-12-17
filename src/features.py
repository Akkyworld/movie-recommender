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


def tags_known_by(ratings, tags):
    """Keep only the tags written before each user's last rating in `ratings`.

    Tags have dates too. Without this, a model scored on a user's future
    ratings could learn from tags that user wrote in that same future.
    """
    last_rating = ratings.groupby("userId")["timestamp"].max()
    # Users with no ratings in `ratings` get NaN, and NaN comparisons are False
    return tags[tags["timestamp"] <= tags["userId"].map(last_rating)]


def build_tag_features(movies, tags, min_movies=2):
    """Turn each movie's genres plus its user tags into TF-IDF numbers.

    A word must appear on at least `min_movies` movies, because a word used
    on only one movie cannot make two movies look alike.
    """
    tag_text = tags.groupby("movieId")["tag"].apply(
        lambda words: " ".join(words.astype(str))
    )
    documents = movies["genres"] + " " + movies["movieId"].map(tag_text).fillna("")
    # lowercase is on by default, so "Pixar" and "pixar" count as the same word
    vectorizer = TfidfVectorizer(token_pattern=r"[^ ]+", min_df=min_movies)
    features = vectorizer.fit_transform(documents)
    return vectorizer, features
