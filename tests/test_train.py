from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from predictive_maintenance.modeling.train import build_model, evaluate_model


@pytest.fixture
def sample_data():
    """Create synthetic input data and labels."""

    X = pd.DataFrame(
        {
            "Type": ["L", "M", "H", "L", "M", "H"] * 2,
            "Air temperature": [300.0] * 12,
            "Process temperature": [310.0] * 12,
            "Rotational speed": [1500] * 6 + [1200] * 6,
            "Torque": [40.0] * 6 + [65.0] * 6,
            "Tool wear": [20] * 6 + [200] * 6,
        }
    )

    y = pd.Series([0] * 6 + [1] * 6)

    return X, y


@pytest.fixture
def fitted_model(sample_data):
    """Build and train a small Random Forest model."""

    X, y = sample_data

    model = build_model(
        n_estimators=10,
        class_weight="balanced",
    )

    model.fit(X, y)

    return model


def test_build_model():
    model = build_model(
        n_estimators=10,
        class_weight="balanced",
    )

    assert isinstance(model, Pipeline)
    assert "preprocessor" in model.named_steps
    assert "classifier" in model.named_steps

    classifier = model.named_steps["classifier"]

    assert isinstance(classifier, RandomForestClassifier)
    assert classifier.n_estimators == 10
    assert classifier.class_weight == "balanced"
    assert classifier.random_state == 42


@pytest.mark.training
def test_model_training(fitted_model):
    classifier = fitted_model.named_steps["classifier"]

    assert len(classifier.estimators_) == 10
    assert set(classifier.classes_) == {0, 1}


@pytest.mark.training
def test_model_predictions(fitted_model, sample_data):
    X, _ = sample_data

    predictions = fitted_model.predict(X)

    assert len(predictions) == len(X)
    assert set(predictions).issubset({0, 1})


@pytest.mark.training
def test_prediction_probabilities(fitted_model, sample_data):
    X, _ = sample_data

    probabilities = fitted_model.predict_proba(X)

    assert probabilities.shape == (len(X), 2)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(len(X)),
    )


@pytest.mark.training
def test_unknown_category(fitted_model, sample_data):
    X, _ = sample_data

    new_sample = X.iloc[[0]].copy()
    new_sample["Type"] = "UNKNOWN"

    prediction = fitted_model.predict(new_sample)

    assert len(prediction) == 1
    assert prediction[0] in [0, 1]


def test_evaluate_model(monkeypatch, sample_data):
    X, _ = sample_data

    model = Mock()
    model.predict.return_value = np.array([0, 1, 1, 1])

    y_true = pd.Series([0, 0, 1, 1])

    log_metrics = Mock()
    log_dict = Mock()

    monkeypatch.setattr("mlflow.log_metrics", log_metrics)
    monkeypatch.setattr("mlflow.log_dict", log_dict)

    metrics = evaluate_model(model, X.iloc[:4], y_true)

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["balanced_accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1_score"] == pytest.approx(0.8)

    log_metrics.assert_called_once_with(metrics)

    log_dict.assert_called_once_with(
        {
            "TN": 1,
            "FP": 1,
            "FN": 0,
            "TP": 2,
        },
        "confusion_matrix.json",
    )


@pytest.mark.training
def test_overfit_small_dataset(fitted_model, sample_data):
    """Check that the model can learn a small and simple dataset."""
    X, y = sample_data

    accuracy = fitted_model.score(X, y)

    assert accuracy >= 0.90
