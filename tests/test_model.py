import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from predictive_maintenance.features import FEATURES, TARGET

MODEL_PATH = Path("models/random_forest.joblib")
TEST_PATH = Path("data/processed/test.csv")
REPORT_PATH = Path("reports/test_metrics.json")


@pytest.fixture(scope="module")
def trained_model():
    """Load the trained model."""
    assert MODEL_PATH.exists(), "Trained model not found"

    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def test_dataset():
    """Load the real test dataset."""
    assert TEST_PATH.exists(), "Test dataset not found"

    df = pd.read_csv(TEST_PATH)

    X = df[FEATURES]
    y = df[TARGET]

    return X, y


def test_model_input_features(trained_model):
    assert list(trained_model.feature_names_in_) == FEATURES


def test_saved_model_predictions(trained_model, test_dataset):
    X, y = test_dataset

    predictions = trained_model.predict(X)

    assert len(predictions) == len(y)
    assert set(predictions).issubset({0, 1})


def test_saved_model_probabilities(trained_model, test_dataset):
    X, _ = test_dataset

    probabilities = trained_model.predict_proba(X)

    assert probabilities.shape == (len(X), 2)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(len(X)),
    )


def test_evaluation_consistency(trained_model, test_dataset):
    X, y = test_dataset

    predictions = trained_model.predict(X)

    assert REPORT_PATH.exists(), "Evaluation report not found"

    with REPORT_PATH.open(encoding="utf-8") as file:
        report = json.load(file)

    metrics = {
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1_score": f1_score(y, predictions, zero_division=0),
    }

    for name, value in metrics.items():
        assert value == pytest.approx(report[name], abs=0.0001)

    matrix = confusion_matrix(y, predictions, labels=[0, 1])

    assert matrix.tolist() == report["confusion_matrix"]
