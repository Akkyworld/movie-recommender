"""The recommenders. Each one has the same two methods:

fit(ratings, movies)              learn from the training ratings
recommend(liked, seen, n=10)      return the IDs of n movies not in `seen`
"""

import numpy as np

SEED = 42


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
