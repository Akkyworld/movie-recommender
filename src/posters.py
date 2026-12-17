"""Find a poster for every movie, using The Movie Database (TMDB).

MovieLens links each movie to its TMDB ID (data/raw/ml-latest-small/links.csv).
This script asks the TMDB API for each movie's poster file name and saves the
list to data/processed/posters.csv. The app then loads the images straight from
TMDB's image server, which needs no key.

You need a free TMDB API key (themoviedb.org -> Settings -> API). Set it in the
terminal, then run the script from the project folder:

    PowerShell:  $env:TMDB_API_KEY = "<your key>"
    Then:        python src/posters.py

It takes a few minutes. If it stops, run it again: movies already saved are skipped.
Your key is only read from the environment; it is never written to any file.

This product uses the TMDB API but is not endorsed or certified by TMDB.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.data import PROCESSED_DIR, RAW_DIR

POSTERS_PATH = PROCESSED_DIR / "posters.csv"
API_URL = "https://api.themoviedb.org/3/movie/{tmdb_id}"
IMAGE_URL = "https://image.tmdb.org/t/p/w342{path}"
WORKERS = 8      # parallel requests; TMDB allows about 50 per second
SAVE_EVERY = 250  # write progress to disk this often


def poster_url(path):
    """Full image address for a TMDB poster path such as "/abc.jpg"."""
    return IMAGE_URL.format(path=path) if isinstance(path, str) and path.startswith("/") else ""


def load_posters(path=POSTERS_PATH):
    """{movieId: poster path} from the saved list. Empty if it has not been made."""
    if not path.exists():
        return {}
    table = pd.read_csv(path, keep_default_na=False)
    table = table[table["poster_path"].str.startswith("/")]
    return dict(zip(table["movieId"].astype(int), table["poster_path"]))


def fetch_poster_path(tmdb_id, key):
    """Ask TMDB for one movie's poster path. "" if it has none or is not found."""
    headers = {"Accept": "application/json"}
    url = API_URL.format(tmdb_id=int(tmdb_id))
    # A long "API Read Access Token" goes in a header; a short "API Key" in the URL
    if len(key) > 40:
        headers["Authorization"] = f"Bearer {key}"
    else:
        url += f"?api_key={key}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as response:
                return json.load(response).get("poster_path") or ""
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return ""
            if error.code == 401:
                raise SystemExit("TMDB refused the key (401). Check TMDB_API_KEY.") from error
            if error.code == 429:  # too many requests: wait and try again
                time.sleep(2 + attempt * 2)
                continue
            time.sleep(1 + attempt)
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1 + attempt)
    return None  # still failing: leave it for the next run


def save(rows):
    table = pd.DataFrame(rows, columns=["movieId", "tmdbId", "poster_path"]).sort_values("movieId")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(POSTERS_PATH, index=False)


def main():
    key = os.environ.get("TMDB_API_KEY", "").strip()
    if not key:
        raise SystemExit(__doc__)

    links = pd.read_csv(RAW_DIR / "links.csv").dropna(subset=["tmdbId"])
    rows = []
    done = set()
    if POSTERS_PATH.exists():
        previous = pd.read_csv(POSTERS_PATH, keep_default_na=False)
        rows = previous.values.tolist()
        done = set(previous["movieId"])
    todo = links[~links["movieId"].isin(done)]
    print(f"{len(done):,} movies already saved, {len(todo):,} to look up")

    def look_up(row):
        return row.movieId, int(row.tmdbId), fetch_poster_path(row.tmdbId, key)

    failed = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for count, (movie, tmdb_id, path) in enumerate(pool.map(look_up, todo.itertuples()), start=1):
            if path is None:
                failed += 1
            else:
                rows.append([movie, tmdb_id, path])
            if count % SAVE_EVERY == 0:
                save(rows)
                print(f"  {count:,} / {len(todo):,}")
    save(rows)

    found = sum(1 for row in rows if str(row[2]).startswith("/"))
    print(f"Saved {POSTERS_PATH.name}: {found:,} of {len(links):,} movies have a poster")
    if failed:
        print(f"{failed} lookups failed (network). Run the script again to retry them.")


if __name__ == "__main__":
    main()
