"""The recommenders. Each one has the same two methods:

fit(ratings, movies)              learn from the training ratings
recommend(liked, seen, n=10)      return the IDs of n movies not in `seen`

Build and save the model from the project folder with:
    python -m src.recommend
Add a title to see movies similar to it:
    python -m src.recommend "Matrix"
"""

import sys
from pathlib import Path

# Run as a plain script (python src/recommend.py), the project folder is not on
# the import path, so "from src..." would fail. Add it. With "python -m" it is
# already there.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

from src.data import ROOT, load_processed, load_tags
from src.features import (
    build_genre_features,
    build_tag_features,
    build_user_item_matrix,
    tags_known_by,
)

MODEL_PATH = ROOT / "models" / "model.joblib"
SEED = 42
N_NEIGHBOURS = 50  # similar movies kept for each movie
MIN_RATINGS = 10   # fewest ratings a movie needs for item-based filtering
MIN_TAG_MOVIES = 2  # fewest movies a tag word must appear on
N_FACTORS = 200    # hidden taste factors kept by matrix factorisation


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
        """Store the most similar movies, and their scores, for each movie.

        `movie_ids` must be in increasing order, because ties go to the lower ID.
        """
        movie_ids = np.asarray(movie_ids)
        self.neighbours = {}
        # Work on 1,000 movies at a time. The full table would need about 760 MB.
        for start in range(0, len(movie_ids), 1000):
            block = cosine_similarity(features[start:start + 1000], features)
            # Rounding makes equal scores exactly equal on every computer
            block = block.round(6)
            for i, scores in enumerate(block):
                row = start + i
                scores[row] = 0  # a movie is not its own neighbour
                # A stable sort keeps tied movies in movie ID order
                best = np.argsort(-scores, kind="stable")[:N_NEIGHBOURS]
                best = best[scores[best] > 0]
                self.neighbours[int(movie_ids[row])] = list(
                    zip(movie_ids[best].tolist(), scores[best].tolist())
                )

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
        movie_ids, enough = rated_enough(ratings)
        # Flip the table so each row is a movie described by its ratings
        features = build_user_item_matrix(enough, movie_ids).T.tocsr()
        self.find_neighbours(features, movie_ids)
        return self


def rated_enough(ratings):
    """The movies with at least MIN_RATINGS ratings, and only their ratings."""
    counts = ratings["movieId"].value_counts()
    movie_ids = sorted(counts[counts >= MIN_RATINGS].index)
    return movie_ids, ratings[ratings["movieId"].isin(movie_ids)]


class TagRecommender(SimilarityRecommender):
    """Movies are similar when they share genres or words in users' tags."""

    def __init__(self, tags=None):
        # None means read data/raw/ml-latest-small/tags.csv when fitting
        self.tags = tags

    def fit(self, ratings, movies):
        self.popular = PopularRecommender().fit(ratings, movies)
        tags = load_tags() if self.tags is None else self.tags
        # Only tags written within the training period, so nothing leaks
        tags = tags_known_by(ratings, tags)
        self.vectorizer, features = build_tag_features(movies, tags, MIN_TAG_MOVIES)
        self.find_neighbours(features, movies["movieId"])
        return self


class SVDRecommender(SimilarityRecommender):
    """Movies are similar when they score alike on hidden taste factors.

    Truncated SVD (matrix factorisation) squeezes each movie's ratings from
    about 600 users into N_FACTORS numbers. Two movies can then look alike
    even when few users rated both.
    """

    def fit(self, ratings, movies):
        self.popular = PopularRecommender().fit(ratings, movies)
        movie_ids, enough = rated_enough(ratings)
        matrix = build_user_item_matrix(enough, movie_ids).T.tocsr()  # movie rows
        self.svd = TruncatedSVD(n_components=N_FACTORS, random_state=SEED)
        factors = self.svd.fit_transform(matrix)  # one row of N_FACTORS per movie
        self.find_neighbours(factors, movie_ids)
        return self


def build_models(ratings, movies):
    """Train all six recommenders on the same ratings."""
    models = {
        "Random": RandomRecommender(),
        "Most popular": PopularRecommender(),
        "Content-based": ContentRecommender(),
        "Content + tags": TagRecommender(),
        "SVD": SVDRecommender(),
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
    # Scoring is done in src/evaluate.py with separate models. The app's model
    # learns from every rating, because more data gives better recommendations.
    movies, train, validation, test = load_processed()
    ratings = pd.concat([train, validation, test])
    models = build_models(ratings, movies)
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
    counts = ratings["movieId"].value_counts()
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
