from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from predictive_maintenance.api import app

client = TestClient(app)

VALID_INPUT = {
    "machine_type": "L",
    "air_temperature": 300.0,
    "process_temperature": 310.0,
    "rotational_speed": 1500,
    "torque": 40.0,
    "tool_wear": 20,
}


def test_root():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["version"] == "1.0.0"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "model_loaded": True,
    }


def test_predict_normal_operation():
    response = client.post("/predict", json=VALID_INPUT)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 0
    assert result["label"] == "No failure"
    assert 0 <= result["failure_probability"] <= 1


def test_predict_failure():
    payload = {
        **VALID_INPUT,
        "rotational_speed": 1250,
        "torque": 65.0,
        "tool_wear": 190,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 1
    assert result["label"] == "Failure"
    assert 0 <= result["failure_probability"] <= 1


@pytest.mark.parametrize(
    "field, value",
    [
        ("machine_type", "UNKNOWN"),
        ("air_temperature", 100.0),
        ("process_temperature", 500.0),
        ("rotational_speed", 0),
        ("torque", -10.0),
        ("tool_wear", -5),
    ],
)
def test_invalid_input(field, value):
    payload = {**VALID_INPUT, field: value}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_missing_field():
    payload = VALID_INPUT.copy()
    del payload["torque"]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_extra_field():
    payload = {**VALID_INPUT, "unknown_field": 123}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_health_model_unavailable():
    with patch(
        "predictive_maintenance.api.load_model",
        side_effect=FileNotFoundError,
    ):
        response = client.get("/health")

    assert response.status_code == 503


def test_predict_model_unavailable():
    with patch(
        "predictive_maintenance.api.predict_failure",
        side_effect=FileNotFoundError,
    ):
        response = client.post("/predict", json=VALID_INPUT)

    assert response.status_code == 503


def test_openapi_schema():
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/predict" in response.json()["paths"]
