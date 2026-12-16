"""Score the recommenders on ratings they have not seen.

Run from the project folder with:  python -m src.evaluate
"""

import pandas as pd

from src.data import PROCESSED_DIR
from src.recommend import PopularRecommender, RandomRecommender

LIKED = 4.0  # a movie counts as liked when it is rated 4 or higher
K = 10


def precision_at_k(recommended, relevant, k=K):
    """Share of the top k recommendations that the user liked."""
    hits = set(recommended[:k]) & set(relevant)
    return len(hits) / k


def hit_at_k(recommended, relevant, k=K):
    """1 if at least one of the top k was liked, otherwise 0."""
    return int(precision_at_k(recommended, relevant, k) > 0)


def evaluate(model, history, future, k=K):
    """Average both scores over every user who liked something in `future`."""
    seen = history.groupby("userId")["movieId"].apply(set)
    liked = history[history["rating"] >= LIKED].groupby("userId")["movieId"].apply(set)
    relevant = future[future["rating"] >= LIKED].groupby("userId")["movieId"].apply(set)

    precisions, hits = [], []
    for user, liked_later in relevant.items():
        recommended = model.recommend(liked.get(user, set()), seen[user], n=k)
        precisions.append(precision_at_k(recommended, liked_later, k))
        hits.append(hit_at_k(recommended, liked_later, k))

    return {
        "precision@10": sum(precisions) / len(precisions),
        "hit-rate@10": sum(hits) / len(hits),
        "users": len(relevant),
    }


def main():
    movies = pd.read_csv(PROCESSED_DIR / "movies.csv", keep_default_na=False)
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    validation = pd.read_csv(PROCESSED_DIR / "validation.csv")

    models = {"Random": RandomRecommender(), "Most popular": PopularRecommender()}
    scores = {
        name: evaluate(model.fit(train, movies), train, validation)
        for name, model in models.items()
    }
    print("Scores on the validation set")
    print(pd.DataFrame(scores).T.astype({"users": int}).round(4))

    # One user in detail, so the score can be checked by hand
    user = 1
    seen = set(train.loc[train["userId"] == user, "movieId"])
    later = validation[(validation["userId"] == user) & (validation["rating"] >= LIKED)]
    titles = movies.set_index("movieId")["title"]
    print(f"\nMost popular movies that user {user} had not seen (* = hit)")
    for movie in models["Most popular"].recommend(set(), seen):
        print("*" if movie in set(later["movieId"]) else " ", titles[movie])


if __name__ == "__main__":
    main()
