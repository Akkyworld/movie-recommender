"""Phase 1 checks: the data is loaded, cleaned and split correctly."""

import pandas as pd
import pytest

from src.data import clean_movies, load_raw, split_ratings


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def split(raw):
    ratings, _ = raw
    return split_ratings(ratings)


def test_expected_number_of_rows(raw):
    ratings, movies = raw
    assert len(ratings) == 100_836
    assert len(movies) == 9_742


def test_ratings_are_valid(raw):
    ratings, _ = raw
    assert ratings["rating"].between(0.5, 5).all()
    assert ratings.notna().all().all()


def test_movies_are_cleaned(raw):
    _, movies = raw
    cleaned = clean_movies(movies)
    toy_story = cleaned[cleaned["movieId"] == 1].iloc[0]
    assert toy_story["title"] == "Toy Story (1995)"
    assert toy_story["year"] == 1995
    assert toy_story["genres"] == "Adventure Animation Children Comedy Fantasy"
    assert len(cleaned) == len(movies)
    assert not cleaned["genres"].str.contains("no genres", regex=False).any()


def test_split_keeps_every_rating_once(raw, split):
    ratings, _ = raw
    combined = pd.concat(split)
    assert len(combined) == len(ratings)
    assert not combined.duplicated(["userId", "movieId"]).any()


def test_split_follows_time(split):
    train, validation, test = [part.groupby("userId")["timestamp"] for part in split]
    assert (train.max() <= validation.min()).all()
    assert (validation.max() <= test.min()).all()


def test_every_user_is_in_every_set(raw, split):
    ratings, _ = raw
    for part in split:
        assert part["userId"].nunique() == ratings["userId"].nunique()


def test_split_is_the_same_every_time(raw, split):
    ratings, _ = raw
    # Even if the rows arrive in a different order, the split must not change
    shuffled = ratings.sample(frac=1, random_state=0)
    for first, second in zip(split, split_ratings(shuffled)):
        pd.testing.assert_frame_equal(first, second)
