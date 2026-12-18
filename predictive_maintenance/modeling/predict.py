from functools import lru_cache

import joblib
import pandas as pd

from predictive_maintenance.config import MODELS_DIR
from predictive_maintenance.features import FEATURES

MODEL_PATH = MODELS_DIR / "random_forest.joblib"


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the trained Random Forest model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def predict_failure(
    machine_type: str,
    air_temperature: float,
    process_temperature: float,
    rotational_speed: int,
    torque: float,
    tool_wear: int,
) -> dict:
    """Predict machine failure from operating conditions."""

    model = load_model()

    sample = pd.DataFrame(
        [
            {
                "Type": machine_type,
                "Air temperature": air_temperature,
                "Process temperature": process_temperature,
                "Rotational speed": rotational_speed,
                "Torque": torque,
                "Tool wear": tool_wear,
            }
        ],
        columns=FEATURES,
    )

    prediction = int(model.predict(sample)[0])
    probability = float(model.predict_proba(sample)[0, 1])

    return {
        "prediction": prediction,
        "failure_probability": probability,
        "label": "Failure" if prediction == 1 else "No failure",
    }
