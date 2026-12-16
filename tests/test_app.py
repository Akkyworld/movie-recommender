"""App checks: the recommendations the app shows, and the page itself."""

import pytest
from streamlit.testing.v1 import AppTest

from src.data import ROOT
from src.predict import (
    because_you_liked,
    load_model,
    movie_details,
    popular_movies,
    readable_title,
    top_picks,
)

TOY_STORY, MATRIX, GODFATHER = 1, 2571, 858


@pytest.fixture(scope="module")
def model():
    return load_model()


@pytest.fixture(scope="module")
def rare_movie(model):
    """A movie with too few ratings for item-based filtering."""
    known = model["item_based"].neighbours
    return next(int(m) for m in model["movies"]["movieId"] if m not in known)


@pytest.fixture
def app():
    return AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=60).run()


@pytest.mark.parametrize("picks", [[TOY_STORY], [TOY_STORY, MATRIX, GODFATHER]])
def test_ten_new_movies_for_any_picks(model, picks):
    movies = top_picks(model, picks)
    assert len(set(movies)) == 10
    assert not set(movies) & set(picks)


def test_different_tastes_get_different_movies(model):
    assert top_picks(model, [TOY_STORY]) != top_picks(model, [GODFATHER])


def test_because_you_liked_leaves_out_picks(model):
    first = because_you_liked(model, TOY_STORY, [TOY_STORY])
    picks = [TOY_STORY, first[0]]
    second = because_you_liked(model, TOY_STORY, picks)
    assert len(second) == 5
    assert not set(second) & set(picks)


def test_unknown_movie_gives_clear_error(model):
    with pytest.raises(ValueError, match="Unknown movie ID"):
        top_picks(model, [-1])


def test_rare_movie_falls_back_to_popular(model, rare_movie):
    assert because_you_liked(model, rare_movie, [rare_movie]) == []
    assert top_picks(model, [rare_movie]) == popular_movies(model)


def test_titles_are_readable(model):
    assert readable_title("Matrix, The (1999)") == "The Matrix (1999)"
    assert readable_title("Toy Story (1995)") == "Toy Story (1995)"
    assert movie_details(model, [MATRIX])[0]["title"] == "The Matrix (1999)"


def test_page_without_picks_shows_popular_movies(app):
    assert not app.exception
    assert [heading.value for heading in app.subheader] == ["Popular movies"]


def test_page_with_picks_shows_recommendations(app):
    app.multiselect[0].set_value([TOY_STORY, MATRIX]).run()
    assert not app.exception
    assert [heading.value for heading in app.subheader] == [
        "Top picks for you",
        "Because you liked Toy Story (1995)",
        "Because you liked The Matrix (1999)",
    ]


def test_rare_picks_do_not_hide_other_lists(app, rare_movie):
    app.multiselect[0].set_value([MATRIX, GODFATHER, TOY_STORY, rare_movie]).run()
    assert not app.exception
    # "Top picks for you" plus three "Because you liked" lists
    assert len(app.subheader) == 4


def test_page_explains_when_a_pick_has_too_few_ratings(app, rare_movie):
    app.multiselect[0].set_value([rare_movie]).run()
    assert not app.exception
    assert len(app.info) == 1
    assert [heading.value for heading in app.subheader] == ["Popular movies"]


def test_movie_card_adds_a_favorite(app, model):
    first = popular_movies(model)[0]
    app.button(key=f"like_main_{first}").click().run()
    assert not app.exception
    assert app.multiselect[0].value == [first]
    assert app.subheader[0].value == "Top picks for you"


def test_genre_filters_cards(app, model):
    app.pills[0].set_value("Sci-Fi").run()
    assert not app.exception
    cards = [
        button.key for button in app.button
        if button.key and button.key.startswith("like_main_")
    ]
    ids = [int(key.rsplit("_", 1)[1]) for key in cards]
    assert ids
    assert len(ids) <= 10
    assert all("Sci-Fi" in movie["genres"] for movie in movie_details(model, ids))


def test_simple_sign_in_and_sign_out(app):
    next(button for button in app.button if "Sign in" in button.label).click().run()
    app.text_input[0].set_value("Alex")
    next(button for button in app.button if "Let’s find" in button.label).click().run()
    assert not app.exception
    assert app.session_state["viewer"] == "Alex"
    next(button for button in app.button if button.label == "Sign out").click().run()
    assert not app.exception
    assert app.session_state["viewer"] == ""


def test_empty_sign_in_shows_validation(app):
    next(button for button in app.button if "Sign in" in button.label).click().run()
    next(button for button in app.button if "Let’s find" in button.label).click().run()
    assert not app.exception
    assert app.error[0].value == "Please enter your name to continue."
