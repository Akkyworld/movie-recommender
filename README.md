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

Requires Python 3.13. On Windows, in Command Prompt:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.data
python -m pytest tests/
```

`python -m src.data` cleans the raw data and creates the files in `data/processed/`.

## Results

Added in Phase 4.

## Running the app

Added in Phase 5.

## Project structure

```
data/raw/         original dataset, never edited
data/processed/   cleaned and split data, created by src/data.py
notebooks/        exploration and model comparison
src/              all code the app depends on
models/           the trained model
app/              the Streamlit app
tests/            automated checks
```

The layout follows the template given by our professor, adapted for a recommender: `src/train.py` became `src/recommend.py`. We added `tests/` and `src/evaluate.py`.

## AI use

We used an AI assistant (Claude) to help plan the project, write code and tests, and explain concepts. The team reviewed and tested the work. Details are in our report.
