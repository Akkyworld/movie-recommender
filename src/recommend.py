"""The recommenders. Each one has the same two methods:

fit(ratings, movies)              learn from the training ratings
recommend(liked, seen, n=10)      return the IDs of n movies not in `seen`

Build and save the model from the project folder with:
    python -m src.recommend
Add a title to see movies similar to it:
    python -m src.recommend "Matrix"
"""

import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.data import PROCESSED_DIR, ROOT
from src.features import build_genre_features, build_user_item_matrix

MODEL_PATH = ROOT / "models" / "model.joblib"
SEED = 42
N_NEIGHBOURS = 50  # similar movies kept for each movie
MIN_RATINGS = 10   # fewest ratings a movie needs for item-based filtering


class RandomRecommender:
    """Baseline 1: random movies the user has not seen."""

    def fit(self, ratings, movies):
        self.movie_ids = movies["movieId"].to_numpy()
        self.random = np.random.default_rng(SEED)
        return self

    def recommend(self, liked, seen, n=10):
        # `liked` is ignored, because random picks do not depend on taste
        unseen = self.movie_ids[~np.isin(self.movie_ids, list(seen))]
        return self.random.choice(unseen, size=n, replace=False).tolist()


class PopularRecommender:
    """Baseline 2: the most-rated movies the user has not seen."""

    def fit(self, ratings, movies):
        counts = ratings["movieId"].value_counts()
        # Movies nobody rated get 0. Ties are ordered by movieId, so the
        # ranking is the same every time.
        ranking = movies[["movieId"]].assign(
            count=movies["movieId"].map(counts).fillna(0)
        )
        ranking = ranking.sort_values(["count", "movieId"], ascending=[False, True])
        self.ranking = ranking["movieId"].tolist()
        return self

    def recommend(self, liked, seen, n=10):
        # `liked` is ignored, because everyone gets the same popular movies
        seen = set(seen)
        return [movie for movie in self.ranking if movie not in seen][:n]


class SimilarityRecommender:
    """Shared steps for the two recommenders that compare movies.

    They differ only in the numbers that describe each movie: its genres
    (content-based) or the ratings users gave it (item-based).
    """

    def find_neighbours(self, features, movie_ids):
        """Store the most similar movies, and their scores, for each movie."""
        movie_ids = np.asarray(movie_ids)
        # Ask for one extra, because the closest match is usually the movie itself
        search = NearestNeighbors(n_neighbors=N_NEIGHBOURS + 1, metric="cosine")
        distances, positions = search.fit(features).kneighbors(features)
        # Cosine distance is 1 - similarity. Clip removes tiny rounding errors.
        similarities = np.clip(1 - distances, 0, 1)

        self.neighbours = {}
        for row, movie in enumerate(movie_ids):
            keep = (positions[row] != row) & (similarities[row] > 0)
            ids = movie_ids[positions[row][keep]][:N_NEIGHBOURS]
            scores = similarities[row][keep][:N_NEIGHBOURS]
            self.neighbours[int(movie)] = list(zip(ids.tolist(), scores.tolist()))

    def similar_to(self, movie, n=10):
        """The n movies most similar to one movie, best first."""
        return [other for other, _ in self.neighbours.get(movie, [])[:n]]

    def recommend(self, liked, seen, n=10):
        # Every liked movie adds its similarity scores to its neighbours, so a
        # movie that is similar to several liked movies gets a higher total.
        totals = {}
        for movie in liked:
            for other, score in self.neighbours.get(movie, []):
                if other not in seen:
                    totals[other] = totals.get(other, 0) + score

        best = sorted(totals, key=lambda movie: (-totals[movie], movie))[:n]
        if len(best) < n:
            # Not enough similar movies, so fill up with popular ones
            best += self.popular.recommend(liked, set(seen) | set(best), n - len(best))
        return best


class ContentRecommender(SimilarityRecommender):
    """Movies are similar when they share genres."""

    def fit(self, ratings, movies):
        self.popular = PopularRecommender().fit(ratings, movies)
        self.vectorizer, features = build_genre_features(movies)
        self.find_neighbours(features, movies["movieId"])
        return self


class ItemRecommender(SimilarityRecommender):
    """Movies are similar when the same users gave them similar ratings."""

    def fit(self, ratings, movies):
        self.popular = PopularRecommender().fit(ratings, movies)
        # With very few ratings, two movies can look alike by chance
        counts = ratings["movieId"].value_counts()
        movie_ids = sorted(counts[counts >= MIN_RATINGS].index)
        enough = ratings[ratings["movieId"].isin(movie_ids)]
        # Flip the table so each row is a movie described by its ratings
        features = build_user_item_matrix(enough, movie_ids).T.tocsr()
        self.find_neighbours(features, movie_ids)
        return self


def build_models(ratings, movies):
    """Train all four recommenders on the same ratings."""
    models = {
        "Random": RandomRecommender(),
        "Most popular": PopularRecommender(),
        "Content-based": ContentRecommender(),
        "Item-based": ItemRecommender(),
    }
    for model in models.values():
        model.fit(ratings, movies)
    return models


def save_model(models, movies, path=MODEL_PATH):
    """Save everything the app needs in one file."""
    path.parent.mkdir(exist_ok=True)
    bundle = {
        "item_based": models["Item-based"],
        "popular": models["Most popular"],
        "movies": movies,
    }
    joblib.dump(bundle, path, compress=3)


def main():
    movies = pd.read_csv(PROCESSED_DIR / "movies.csv", keep_default_na=False)
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    models = build_models(train, movies)
    save_model(models, movies)
    size = MODEL_PATH.stat().st_size / 1_000_000
    print(f"Saved {MODEL_PATH.name} ({size:.1f} MB)")

    # Show similar movies, so a person can judge whether they make sense
    search = sys.argv[1] if len(sys.argv) > 1 else "Toy Story"
    titles = movies.set_index("movieId")["title"]
    found = titles[titles.str.contains(search, case=False, regex=False)]
    if found.empty:
        print(f"No movie title contains '{search}'")
        return
    # If several titles match, use the one with the most ratings
    counts = train["movieId"].value_counts()
    movie = max(found.index, key=lambda movie_id: counts.get(movie_id, 0))
    for name in ["Content-based", "Item-based"]:
        print(f"\n{name}: similar to {titles[movie]}")
        similar = models[name].similar_to(movie, 5)
        for other in similar:
            print("  ", titles[other])
        if not similar:
            print("   (none: this movie has too few ratings)")


if __name__ == "__main__":
    # Importing main makes joblib record the classes as src.recommend.ItemRecommender.
    # Without this they are recorded as __main__, and the app cannot load the file.
    from src.recommend import main as run

    run()
