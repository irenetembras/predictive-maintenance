import os
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request, Response
import gradio as gr
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from predictive_maintenance.gui import demo
from predictive_maintenance.modeling.predict import (
    load_model,
    predict_failure,
)
from predictive_maintenance.schemas import (
    MachineInput,
    PredictionOutput,
)

app = FastAPI(
    title="Predictive Maintenance API",
    description="Machine failure prediction using industrial sensor data.",
    version="1.0.0",
)

# Prometheus metrics
HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)

HTTP_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"],
)

MONITORED_ROUTES = {
    ("GET", "/"),
    ("GET", "/health"),
    ("POST", "/predict"),
}


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    method = request.method
    endpoint = request.url.path

    if (method, endpoint) not in MONITORED_ROUTES:
        return await call_next(request)

    start_time = perf_counter()
    status = 500

    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        HTTP_REQUESTS.labels(
            method=method,
            endpoint=endpoint,
            status=str(status),
        ).inc()

        HTTP_DURATION.labels(
            method=method,
            endpoint=endpoint,
        ).observe(perf_counter() - start_time)


@app.get("/metrics", include_in_schema=False)
def metrics():
    """Expose metrics for Prometheus."""
    if os.getenv("ENABLE_METRICS", "false").lower() != "true":
        raise HTTPException(status_code=404, detail="Metrics disabled")

    return Response(
        content=generate_latest(),
        headers={"Content-Type": CONTENT_TYPE_LATEST},
    )


@app.get("/")
def root():
    """Return basic API information."""
    return {
        "message": "Predictive Maintenance API",
        "version": "1.0.0",
    }


@app.get("/health")
def health():
    """Check that the trained model is available."""
    try:
        load_model()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Model unavailable",
        ) from exc

    return {
        "status": "healthy",
        "model_loaded": True,
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(data: MachineInput):
    """Predict machine failure from sensor data."""
    try:
        return predict_failure(**data.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Model unavailable",
        ) from exc


app = gr.mount_gradio_app(app, demo, path="/gradio")
