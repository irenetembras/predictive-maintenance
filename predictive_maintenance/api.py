from fastapi import FastAPI, HTTPException
import gradio as gr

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
