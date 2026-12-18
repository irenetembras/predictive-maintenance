import pandas as pd
import pytest

from predictive_maintenance.features import FEATURES


def make_sample(**changes):
    """Create a machine sample with normal operating conditions."""
    sample = {
        "Type": "L",
        "Air temperature": 300.0,
        "Process temperature": 310.0,
        "Rotational speed": 1500,
        "Torque": 40.0,
        "Tool wear": 20,
    }

    sample.update(changes)

    return pd.DataFrame([sample], columns=FEATURES)


# INVARIANCE TESTS (INV)


@pytest.mark.parametrize("delta", [-0.1, 0.1])
def test_temperature_invariance(trained_model, delta):
    """Small temperature perturbations should preserve the prediction."""
    original = make_sample()

    modified = make_sample(
        **{
            "Air temperature": 300.0 + delta,
            "Process temperature": 310.0 + delta,
        }
    )

    original_prediction = trained_model.predict(original)[0]
    modified_prediction = trained_model.predict(modified)[0]

    assert original_prediction == modified_prediction


# DIRECTIONAL EXPECTATION TESTS (DIR)


def test_increasing_wear_risk(trained_model):
    """High tool wear under elevated torque should increase failure risk."""
    low_wear = make_sample(
        **{
            "Rotational speed": 1250,
            "Torque": 65.0,
            "Tool wear": 20,
        }
    )

    high_wear = make_sample(
        **{
            "Rotational speed": 1250,
            "Torque": 65.0,
            "Tool wear": 190,
        }
    )

    low_risk = trained_model.predict_proba(low_wear)[0, 1]
    high_risk = trained_model.predict_proba(high_wear)[0, 1]

    assert high_risk > low_risk


# MINIMUM FUNCTIONALITY TESTS (MFT)


@pytest.mark.parametrize(
    "changes, expected_label",
    [
        pytest.param({}, 0, id="normal-operation"),
        pytest.param(
            {
                "Rotational speed": 2500,
                "Torque": 12.0,
            },
            1,
            id="power-failure",
        ),
        pytest.param(
            {
                "Rotational speed": 1250,
                "Torque": 65.0,
                "Tool wear": 190,
            },
            1,
            id="overstrain-failure",
        ),
    ],
)
def test_minimum_functionality(trained_model, changes, expected_label):
    """The model should classify basic operating scenarios correctly."""
    sample = make_sample(**changes)

    prediction = trained_model.predict(sample)[0]

    assert prediction == expected_label
