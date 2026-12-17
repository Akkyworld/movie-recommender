"""Recommender checks: the four similarity recommenders and the saved model."""

import joblib
import pytest

from src.data import clean_movies, load_raw, split_ratings
from src.evaluate import evaluate
from src.recommend import MODEL_PATH, N_NEIGHBOURS, build_models, save_model

NAMES = ["Content-based", "Content + tags", "SVD", "Item-based"]
TOY_STORY = 1


@pytest.fixture(scope="module")
def data():
    ratings, movies = load_raw()
    train, validation, _ = split_ratings(ratings)
    return train, validation, clean_movies(movies)


@pytest.fixture(scope="module")
def models(data):
    train, _, movies = data
    return build_models(train, movies)


@pytest.mark.parametrize("name", NAMES)
def test_neighbours_are_valid(models, name):
    for movie, neighbours in models[name].neighbours.items():
        ids = [other for other, _ in neighbours]
        scores = [score for _, score in neighbours]
        assert movie not in ids, "A movie must not be similar to itself"
        assert len(ids) == len(set(ids)) <= N_NEIGHBOURS
        assert all(0 < score <= 1 for score in scores)
        assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("name", NAMES)
def test_ten_unseen_movies(data, models, name):
    train, _, _ = data
    history = train[train["userId"] == 1]
    seen = set(history["movieId"])
    liked = set(history.loc[history["rating"] >= 4, "movieId"])
    recommended = models[name].recommend(liked, seen)
    assert len(set(recommended)) == 10
    assert not set(recommended) & seen


@pytest.mark.parametrize("name", NAMES)
def test_no_liked_movies_gives_popular_movies(models, name):
    popular = models["Most popular"].recommend(set(), set())
    assert models[name].recommend(set(), set()) == popular


def test_movie_with_one_rating_still_works(data, models):
    train, _, _ = data
    counts = train["movieId"].value_counts()
    rare = int(counts[counts == 1].index[0])
    assert models["Item-based"].similar_to(rare) == []
    assert len(models["Item-based"].recommend({rare}, {rare})) == 10


def test_item_based_beats_most_popular(data, models):
    train, validation, _ = data
    item = evaluate(models["Item-based"], train, validation)
    popular = evaluate(models["Most popular"], train, validation)
    assert item["precision@10"] > popular["precision@10"]


def test_model_gives_same_results_after_reloading(data, models, tmp_path):
    _, _, movies = data
    path = tmp_path / "model.joblib"
    save_model(models, movies, path)
    loaded = joblib.load(path)["item_based"]
    before = models["Item-based"].recommend({TOY_STORY}, {TOY_STORY})
    assert loaded.recommend({TOY_STORY}, {TOY_STORY}) == before


def test_saved_model_file_is_ready_for_the_app():
    assert MODEL_PATH.exists(), "Run: python -m src.recommend"
    assert MODEL_PATH.stat().st_size < 50_000_000
    bundle = joblib.load(MODEL_PATH)
    assert set(bundle) == {"item_based", "popular", "movies"}
    # If this says __main__, the app cannot load the model
    assert type(bundle["item_based"]).__module__ == "src.recommend"
