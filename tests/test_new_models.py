"""Checks for the two newer models: content + tags, and SVD (matrix factorisation)."""

import pandas as pd
import pytest

from src.data import clean_movies, load_raw, split_ratings
from src.evaluate import evaluate
from src.features import build_tag_features, tags_known_by
from src.recommend import (
    N_FACTORS,
    ContentRecommender,
    PopularRecommender,
    SVDRecommender,
    TagRecommender,
)


@pytest.fixture(scope="module")
def data():
    ratings, movies = load_raw()
    train, validation, _ = split_ratings(ratings)
    return train, validation, clean_movies(movies)


def test_tags_written_after_training_are_dropped():
    ratings = pd.DataFrame({"userId": [1, 1], "movieId": [10, 20], "timestamp": [100, 200]})
    tags = pd.DataFrame({
        "userId": [1, 1, 2],
        "movieId": [10, 10, 10],
        "tag": ["before", "after", "unknown user"],
        "timestamp": [150, 300, 50],
    })
    # User 1's last rating is at 200, and user 2 has no ratings at all
    assert tags_known_by(ratings, tags)["tag"].tolist() == ["before"]


def test_shared_tag_makes_movies_similar():
    movies = pd.DataFrame({"movieId": [1, 2, 3], "genres": ["Drama", "Drama", "Drama"]})
    tags = pd.DataFrame({"movieId": [1, 2], "tag": ["Pixar", "pixar"]})
    model = TagRecommender(tags=tags.assign(userId=1, timestamp=0))
    ratings = pd.DataFrame({"userId": [1], "movieId": [1], "rating": [5.0], "timestamp": [1]})
    model.fit(ratings, movies)
    # Same genre for all three, but only movies 1 and 2 share the tag
    assert model.similar_to(1)[0] == 2


def test_tag_used_on_one_movie_is_ignored():
    movies = pd.DataFrame({"movieId": [1, 2], "genres": ["Drama", "Comedy"]})
    tags = pd.DataFrame({"movieId": [1, 1, 2], "tag": ["rare", "shared", "shared"]})
    vectorizer, _ = build_tag_features(movies, tags, min_movies=2)
    assert "rare" not in vectorizer.vocabulary_
    assert "shared" in vectorizer.vocabulary_


def test_svd_keeps_the_chosen_number_of_factors(data):
    train, _, movies = data
    model = SVDRecommender().fit(train, movies)
    assert model.svd.n_components == N_FACTORS


def test_svd_beats_most_popular(data):
    train, validation, movies = data
    svd = evaluate(SVDRecommender().fit(train, movies), train, validation)
    popular = evaluate(PopularRecommender().fit(train, movies), train, validation)
    assert svd["precision@10"] > popular["precision@10"]


def test_tags_do_not_make_content_based_worse(data):
    train, validation, movies = data
    tags = evaluate(TagRecommender().fit(train, movies), train, validation)
    genres = evaluate(ContentRecommender().fit(train, movies), train, validation)
    assert tags["precision@10"] >= genres["precision@10"]
