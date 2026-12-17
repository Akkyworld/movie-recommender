"""Train the app's model and save it to models/model.joblib.

The course template names the training script src/train.py. For a recommender
the training code lives in src/recommend.py, and this file simply runs it, so
either command works from the project folder:

    python src/train.py
    python src/recommend.py
"""

import sys
from pathlib import Path

# Run as a plain script, the project folder is not on the import path. Add it.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.recommend import main  # noqa: E402

if __name__ == "__main__":
    main()
