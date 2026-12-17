"""Load the MovieLens data, clean it, and split it by time.

Run from the project folder with:  python -m src.data
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "ml-latest-small"
PROCESSED_DIR = ROOT / "data" / "processed"

# Oldest 70% of each user's ratings = training, next 10% = validation,
# newest 20% = test.
TRAIN_END = 0.7
VALIDATION_END = 0.8


def load_raw():
    """Read the original ratings and movies files."""
    ratings = pd.read_csv(RAW_DIR / "ratings.csv")
    movies = pd.read_csv(RAW_DIR / "movies.csv")
    return ratings, movies


def load_tags():
    """Read the original tags file: free-text words users attached to movies."""
    return pd.read_csv(RAW_DIR / "tags.csv", keep_default_na=False)


def clean_movies(movies):
    """Tidy the titles, add a year column, and separate genres with spaces."""
    movies = movies.copy()
    movies["title"] = movies["title"].str.strip()

    # "Toy Story (1995)" -> 1995. A few titles have no year, so it stays empty.
    year = movies["title"].str.extract(r"\((\d{4})\)$")[0]
    movies["year"] = year.astype("Int64")

    # "Adventure|Comedy" -> "Adventure Comedy"
    movies["genres"] = (
        movies["genres"]
        .replace("(no genres listed)", "")
        .str.replace("|", " ", regex=False)
    )
    return movies


def split_ratings(ratings):
    """Split each user's ratings by time into train, validation and test."""
    # Some ratings share the same second, so movieId breaks the tie.
    # Without it, the split could change between runs.
    ratings = ratings.sort_values(["userId", "timestamp", "movieId"])

    # How far through their own history each rating is: 0 = oldest, near 1 = newest
    by_user = ratings.groupby("userId")
    position = by_user.cumcount() / by_user["movieId"].transform("size")

    train = ratings[position < TRAIN_END]
    validation = ratings[(position >= TRAIN_END) & (position < VALIDATION_END)]
    test = ratings[position >= VALIDATION_END]
    return train, validation, test


def load_processed():
    """Read the cleaned movies and the three sets of ratings."""
    # keep_default_na=False keeps an empty genre as "" instead of a missing value
    movies = pd.read_csv(PROCESSED_DIR / "movies.csv", keep_default_na=False)
    train, validation, test = [
        pd.read_csv(PROCESSED_DIR / f"{name}.csv")
        for name in ("train", "validation", "test")
    ]
    return movies, train, validation, test


def main():
    ratings, movies = load_raw()
    train, validation, test = split_ratings(ratings)

    tables = {
        "movies": clean_movies(movies),
        "train": train,
        "validation": validation,
        "test": test,
    }
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        print(f"Saved {name}.csv with {len(table):,} rows")


if __name__ == "__main__":
    main()
