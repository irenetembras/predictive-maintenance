from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from predictive_maintenance.api import app

client = TestClient(app)


def test_metrics_disabled(monkeypatch):
    monkeypatch.setenv("ENABLE_METRICS", "false")

    response = client.get("/metrics")

    assert response.status_code == 404


def test_metrics_enabled(monkeypatch):
    monkeypatch.setenv("ENABLE_METRICS", "true")

    response = client.get("/metrics")

    assert response.status_code == 200
    assert "http_requests_total" in response.text
    assert "http_request_duration_seconds" in response.text


def test_request_metrics():
    labels = {
        "method": "GET",
        "endpoint": "/health",
        "status": "200",
    }

    before = REGISTRY.get_sample_value("http_requests_total", labels) or 0

    response = client.get("/health")

    after = REGISTRY.get_sample_value("http_requests_total", labels)

    assert response.status_code == 200
    assert after == before + 1
