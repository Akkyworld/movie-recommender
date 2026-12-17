"""Score the recommenders on ratings they have not seen.

Run from the project folder with:
    python -m src.evaluate          scores on the validation set
    python -m src.evaluate test     final scores on the test set
"""

import sys
from pathlib import Path

# Let "python src/evaluate.py" work as well as "python -m src.evaluate"
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.data import load_processed
from src.recommend import build_models

LIKED = 4.0  # a movie counts as liked when it is rated 4 or higher
K = 10


def precision_at_k(recommended, relevant, k=K):
    """Share of the top k recommendations that the user liked."""
    hits = set(recommended[:k]) & set(relevant)
    return len(hits) / k


def hit_at_k(recommended, relevant, k=K):
    """1 if at least one of the top k was liked, otherwise 0."""
    return int(precision_at_k(recommended, relevant, k) > 0)


def liked_movies(ratings):
    """The set of movies each user rated 4 or higher."""
    return ratings[ratings["rating"] >= LIKED].groupby("userId")["movieId"].apply(set)


def score_users(model, history, future, k=K):
    """Both scores for every user who liked something in `future`."""
    seen = history.groupby("userId")["movieId"].apply(set)
    liked = liked_movies(history)

    rows = []
    for user, liked_later in liked_movies(future).items():
        recommended = model.recommend(liked.get(user, set()), seen[user], n=k)
        rows.append({
            "userId": user,
            "precision@10": precision_at_k(recommended, liked_later, k),
            "hit-rate@10": hit_at_k(recommended, liked_later, k),
        })
    return pd.DataFrame(rows).set_index("userId")


def evaluate(model, history, future, k=K):
    """Average both scores over all the scored users."""
    scores = score_users(model, history, future, k)
    return {**scores.mean().to_dict(), "users": len(scores)}


def get_history_and_future(stage):
    """Choose what the models learn from, and what they are scored on."""
    movies, train, validation, test = load_processed()
    if stage == "test":
        # The settings are already chosen, so validation can be learned from too
        return movies, pd.concat([train, validation]), test
    return movies, train, validation


def main():
    stage = "test" if "test" in sys.argv[1:] else "validation"
    movies, history, future = get_history_and_future(stage)
    models = build_models(history, movies)
    scores = {
        name: evaluate(model, history, future) for name, model in models.items()
    }
    print(f"Scores on the {stage} set")
    print(pd.DataFrame(scores).T.astype({"users": int}).round(4))

    # One user in detail, so the score can be checked by hand
    user = 1
    seen = set(history.loc[history["userId"] == user, "movieId"])
    liked = liked_movies(history)[user]
    liked_later = liked_movies(future)[user]
    titles = movies.set_index("movieId")["title"]
    for name in ["Most popular", "Item-based"]:
        print(f"\n{name} recommendations for user {user} (* = hit)")
        for movie in models[name].recommend(liked, seen):
            print("*" if movie in liked_later else " ", titles[movie])


if __name__ == "__main__":
    main()
