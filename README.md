# Movie Recommender

Pick a few movies you like and get 10 others you might enjoy.

## Problem

Streaming services offer far more movies than anyone can browse. This project ranks movies a user has not seen by how well they match that user's taste. It is an unsupervised / recommender project (Track B).

## Data

We use **MovieLens `ml-latest-small`**: 100,836 ratings of 9,742 movies by 610 users, collected between March 1996 and September 2018.

- **Source:** https://grouplens.org/datasets/movielens/latest/
- **Downloaded:** 16 December 2026. The copy in `data/raw/ml-latest-small/` is frozen and never edited.
- **Licence:** the data may be shared under the same licence conditions, and may not be used commercially without permission. The full terms are in `data/raw/ml-latest-small/README.txt`.
- **Citation:** F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872

This project is not endorsed by the University of Minnesota or GroupLens.

## Setup

Requires Python 3.14. On Windows, in Command Prompt:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.data
python -m pytest tests/
```

`python -m src.data` cleans the raw data and creates the files in `data/processed/`.

## Results

Each model recommends 10 movies to each user, and we check them against ratings kept hidden from it. The final scores are on the test set, averaged over the 591 users who liked at least one movie in it.

| Model | Precision@10 | Hit-rate@10 |
|---|---|---|
| Random (baseline) | 0.2% | 1.7% |
| Most popular (baseline) | 5.6% | 31.1% |
| Content-based (genres) | 0.8% | 7.6% |
| Content-based (genres + user tags) | 0.8% | 7.3% |
| SVD matrix factorisation (200 factors) | 7.6% | 41.5% |
| **Item-based collaborative filtering** | **7.8%** | **42.3%** |

- **Precision@10:** the share of the 10 recommended movies that the user went on to rate 4 or higher.
- **Hit-rate@10:** the share of users who got at least one such movie.

Tags did not help, because only 16% of movies have any. SVD came a close second. Settings for item-based, SVD and tags were chosen on the validation set only.

We use the item-based model in the app. To get these numbers again, run `python -m src.evaluate test`. The full comparison and its limitations are in `notebooks/02_modeling.ipynb`.

## Running the app

After the setup above, start the app with:

```
streamlit run app/app.py
```

It opens in your browser at http://localhost:8501. Press `Ctrl+C` in Command Prompt to stop it.

### Run with Docker

No Python setup is needed, only [Docker Desktop](https://www.docker.com/products/docker-desktop/). From the project folder, run:

```
docker compose up --build
```

The first build takes a few minutes. Then open http://localhost:8501. Press `Ctrl+C` to stop the app, and run `docker compose down` to remove the container.

The image contains the app, `src/`, the data and the trained model in `models/model.joblib`, so it works from a fresh clone of the repository.

### Frame interface

The app includes a cinematic homepage, searchable favorites, genre filters, and
poster cards. Choose **More like this** on any card to add it to your favorites
and refresh your recommendations. The layout adapts to smaller screens.

**Sign in** is a lightweight, name-only session profile, not authentication.
It does not create an account or persist personal data; you can browse as a guest.
Favorites and your name last only for the current Streamlit session.

Artwork for a few popular films is bundled in `app/assets/`. Every other film
gets its poster from [TMDB](https://www.themoviedb.org/) (The Movie Database),
using the TMDB ID that MovieLens gives in `links.csv`. A film with no poster, or
whose image fails to load, shows a typographic cover instead.

To fetch the poster list (once, a few minutes), get a free API key from
themoviedb.org (Settings → API), then run:

```
$env:TMDB_API_KEY = "<your key>"   # PowerShell; on macOS/Linux: export TMDB_API_KEY=...
python src/posters.py
```

This saves `data/processed/posters.csv` (poster file names only, no key). Commit
that file so the deployed app has the posters too; images then load from TMDB's
image server with no key needed. If the file is missing, the app still works and
shows typographic covers.

All artwork belongs to its respective rights holders. This product uses the TMDB
API but is not endorsed or certified by TMDB. Google Fonts is optional; system
fonts are the fallback.

- **Nothing picked:** the app shows popular movies.
- **One or more movies picked:** it shows 10 "Top picks for you", and up to three "Because you liked..." lists.

The trained model is included in `models/model.joblib`. To build it again, run `python src/train.py` (or `python -m src.recommend`; both do the same thing).

## Project structure

```
data/raw/         original dataset, never edited
data/processed/   cleaned and split data (src/data.py), poster list (src/posters.py)
notebooks/        exploration and model comparison
src/              all code the app depends on
models/           the trained model
app/              the Streamlit app
tests/            automated checks
```

The layout follows the template given by our professor, adapted for a recommender: the training code lives in `src/recommend.py`, and `src/train.py` simply runs it, so the template's `python src/train.py` still works. We added `tests/` and `src/evaluate.py`.

## Use of AI assistants

As the course's academic-integrity rules ask, this section says where we used an AI assistant and how.

- **Streamlit app:** we used **Claude** (Anthropic) to help build the app's "Frame" interface in `app/app.py` and `app/style.css`: the homepage layout, poster cards, search, genre filters and styling. The recommendations it shows come from our own code in `src/`.
- **Presentation:** we used **Claude** to help design and build our presentation slides (submitted separately), including the animations, the charts redrawn from our notebooks, and the speaker scripts. Every number on the slides comes from our notebooks and evaluation results.
- **Everything else is our own work:** the problem framing, data cleaning and time-based split, the exploration notebook, the baselines and recommenders, the evaluation, the model comparison and the unit tests.

We reviewed all AI-assisted work, checked it against our results, and can explain every part of it.

