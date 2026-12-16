"""Baseline checks: features, baselines and scoring."""

import pandas as pd
import pytest

from src.data import clean_movies, load_raw, split_ratings
from src.evaluate import evaluate, hit_at_k, precision_at_k
from src.features import build_genre_features, build_user_item_matrix
from src.recommend import PopularRecommender, RandomRecommender


@pytest.fixture(scope="module")
def data():
    ratings, movies = load_raw()
    train, validation, _ = split_ratings(ratings)
    return train, validation, clean_movies(movies)


def test_metrics_match_hand_calculation():
    recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    # Movies 2 and 5 are hits, 99 was never recommended: 2 / 10 = 0.2
    assert precision_at_k(recommended, {2, 5, 99}) == 0.2
    assert hit_at_k(recommended, {2, 5, 99}) == 1
    assert precision_at_k(recommended, {99}) == 0
    assert hit_at_k(recommended, {99}) == 0


def test_evaluate_matches_hand_calculation():
    class FixedModel:
        def recommend(self, liked, seen, n=10):
            return list(range(1, 11))

    history = pd.DataFrame({"userId": [1, 2, 3], "movieId": 50, "rating": 5.0})
    future = pd.DataFrame({
        "userId": [1, 1, 2, 3],
        "movieId": [1, 2, 99, 3],
        "rating": [5.0, 4.0, 5.0, 2.0],
    })
    # User 1: 2 hits (0.2). User 2: 0 hits. User 3 liked nothing, so is left out.
    scores = evaluate(FixedModel(), history, future)
    assert scores["precision@10"] == pytest.approx(0.1)
    assert scores["hit-rate@10"] == pytest.approx(0.5)
    assert scores["users"] == 2


@pytest.mark.parametrize("model_class", [RandomRecommender, PopularRecommender])
def test_baselines_return_ten_unseen_movies(data, model_class):
    train, _, movies = data
    model = model_class().fit(train, movies)
    seen = set(train.loc[train["userId"] == 1, "movieId"])
    recommended = model.recommend(set(), seen)
    assert len(set(recommended)) == 10
    assert not set(recommended) & seen


def test_same_seed_gives_same_random_movies(data):
    train, _, movies = data
    first = RandomRecommender().fit(train, movies).recommend(set(), set())
    second = RandomRecommender().fit(train, movies).recommend(set(), set())
    assert first == second


def test_most_popular_movie_comes_first(data):
    train, _, movies = data
    top = PopularRecommender().fit(train, movies).recommend(set(), set())[0]
    assert (train["movieId"] == top).sum() == train.groupby("movieId").size().max()


def test_matrix_holds_only_training_ratings(data):
    train, _, movies = data
    matrix = build_user_item_matrix(train, movies["movieId"])
    assert matrix.shape == (610, 9_742)
    assert matrix.nnz == len(train)
    assert matrix.sum() == train["rating"].sum()


def test_genre_features_have_one_row_per_movie(data):
    _, _, movies = data
    vectorizer, features = build_genre_features(movies)
    assert features.shape[0] == len(movies)
    assert "sci-fi" in vectorizer.get_feature_names_out()


def test_most_popular_beats_random(data):
    train, validation, movies = data
    popular = evaluate(PopularRecommender().fit(train, movies), train, validation)
    random = evaluate(RandomRecommender().fit(train, movies), train, validation)
    assert popular["precision@10"] > random["precision@10"]
