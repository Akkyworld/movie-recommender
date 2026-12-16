"""Phase 0 checks: the project is set up correctly on this computer."""

import importlib
from pathlib import Path

import pytest

# The project folder is one level above tests/
ROOT = Path(__file__).resolve().parent.parent

REQUIRED_PATHS = [
    "README.md",
    "requirements.txt",
    ".gitignore",
    "data/processed",
    "models",
]

DATA_FILES = ["ratings.csv", "movies.csv", "tags.csv", "links.csv", "README.txt"]

# scikit-learn is imported under the name "sklearn"
LIBRARIES = [
    "pandas", "numpy", "scipy", "sklearn", "matplotlib",
    "seaborn", "joblib", "streamlit", "jupyter", "pytest",
]


@pytest.mark.parametrize("path", REQUIRED_PATHS)
def test_required_path_exists(path):
    assert (ROOT / path).exists(), f"Missing: {path}"


@pytest.mark.parametrize("name", DATA_FILES)
def test_dataset_file_exists(name):
    path = ROOT / "data" / "raw" / "ml-latest-small" / name
    assert path.is_file(), f"Missing dataset file: {name}"


@pytest.mark.parametrize("library", LIBRARIES)
def test_library_imports(library):
    importlib.import_module(library)
