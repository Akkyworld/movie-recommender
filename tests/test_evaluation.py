"""Evaluation checks: the final scores, the notebook and the app's model."""

import json

import joblib
import pandas as pd
import pytest

from src.data import ROOT, load_processed
from src.evaluate import evaluate, get_history_and_future, score_users
from src.recommend import MODEL_PATH, ItemRecommender, build_models


@pytest.fixture(scope="module")
def final():
    movies, history, future = get_history_and_future("test")
    return build_models(history, movies), history, future


def test_no_test_ratings_are_used_for_training():
    _, history, future = get_history_and_future("test")
    _, _, _, test = load_processed()
    assert len(future) == len(test)
    overlap = history.merge(future, on=["userId", "movieId"])
    assert overlap.empty


def test_all_models_are_scored_on_the_same_users(final):
    models, history, future = final
    users = [list(score_users(m, history, future).index) for m in models.values()]
    assert all(group == users[0] for group in users)


def test_scores_are_between_0_and_1(final):
    models, history, future = final
    for model in models.values():
        scores = evaluate(model, history, future)
        assert 0 <= scores["precision@10"] <= scores["hit-rate@10"] <= 1


def test_notebook_ran_without_errors_and_matches_the_code():
    # Build new models, because the random baseline gives different movies
    # the second time the same model is scored
    movies, history, future = get_history_and_future("test")
    models = build_models(history, movies)

    path = ROOT / "notebooks" / "02_modeling.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert all(cell["execution_count"] for cell in code), "Run all the cells"
    outputs = [output for cell in code for output in cell["outputs"]]
    assert all(output["output_type"] != "error" for output in outputs)

    # The final scores shown in the notebook must match a fresh calculation
    for model in models.values():
        score = evaluate(model, history, future)["precision@10"]
        assert f"{score:.4f}" in json.dumps(outputs)


def test_app_model_learned_from_all_ratings():
    movies, train, validation, test = load_processed()
    ratings = pd.concat([train, validation, test])
    assert len(ratings) == 100_836
    expected = ItemRecommender().fit(ratings, movies)
    saved = joblib.load(MODEL_PATH)["item_based"]
    assert saved.neighbours == expected.neighbours
