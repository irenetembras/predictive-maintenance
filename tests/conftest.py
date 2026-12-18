from pathlib import Path

import joblib
import pytest

MODEL_PATH = Path("models/random_forest.joblib")


@pytest.fixture(scope="module")
def trained_model():
    """Load the trained model."""
    assert MODEL_PATH.exists(), "Trained model not found"

    return joblib.load(MODEL_PATH)
