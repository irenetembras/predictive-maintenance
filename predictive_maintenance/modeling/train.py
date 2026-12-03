
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROCESSED_DATA_DIR = Path("data/processed")
MODELS_DIR = Path("models")

RANDOM_STATE = 42
TARGET = "Machine failure"


def evaluate_model(model, X_val, y_val):
    """Evaluate the model on the validation dataset."""

    y_pred = model.predict(X_val)

    metrics = {
        "accuracy": accuracy_score(y_val, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_val, y_pred
        ),
        "precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_val, y_pred, zero_division=0
        ),
    }

    matrix = confusion_matrix(
        y_val, y_pred, labels=[0, 1]
    )

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("Confusion matrix:")
    print(matrix)

    mlflow.log_metrics(metrics)

    mlflow.log_dict(
        {
            "TN": int(matrix[0, 0]),
            "FP": int(matrix[0, 1]),
            "FN": int(matrix[1, 0]),
            "TP": int(matrix[1, 1]),
        },
        "confusion_matrix.json",
    )

    return metrics


def build_model(n_estimators, class_weight):
    """Build the preprocessing and classification pipeline."""

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                ["Type"],
            )
        ],
        remainder="passthrough",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                    n_jobs=2,
                ),
            ),
        ]
    )


def main():

    # Configure MLflow
    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5000",
        )
    )
    mlflow.set_experiment("predictive-maintenance")

    # Load datasets
    train = pd.read_csv(
        PROCESSED_DATA_DIR / "train.csv"
    )
    val = pd.read_csv(
        PROCESSED_DATA_DIR / "val.csv"
    )

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]

    X_val = val.drop(columns=[TARGET])
    y_val = val[TARGET]

    # Dataset metadata for experiment tracking
    train_dataset = mlflow.data.from_pandas(
        train, name="training", targets=TARGET
    )

    val_dataset = mlflow.data.from_pandas(
        val, name="validation", targets=TARGET
    )

    # Baseline experiment
    with mlflow.start_run(run_name="Dummy Classifier"):

        print("\n--- Dummy Classifier ---")

        baseline = DummyClassifier(
            strategy="most_frequent"
        )

        baseline.fit(X_train, y_train)

        mlflow.log_param(
            "model_type", "DummyClassifier"
        )
        mlflow.log_param(
            "strategy", "most_frequent"
        )

        mlflow.log_input(
            train_dataset, context="training"
        )
        mlflow.log_input(
            val_dataset, context="validation"
        )

        evaluate_model(baseline, X_val, y_val)

    # Random Forest configurations
    configurations = [
        (100, "balanced"),
        (100, None),
        (200, "balanced"),
        (200, None),
    ]

    best_model = None
    best_f1 = -1
    best_run = None

    for n_estimators, class_weight in configurations:

        run_name = (
            f"RF_{n_estimators}_{class_weight}"
        )

        with mlflow.start_run(run_name=run_name):

            print(f"\n--- {run_name} ---")

            model = build_model(
                n_estimators, class_weight
            )

            mlflow.log_params({
                "model_type": "RandomForestClassifier",
                "n_estimators": n_estimators,
                "class_weight": str(class_weight),
                "random_state": RANDOM_STATE,
                "n_jobs": 2,
            })

            mlflow.log_input(
                train_dataset, context="training"
            )
            mlflow.log_input(
                val_dataset, context="validation"
            )

            model.fit(X_train, y_train)

            metrics = evaluate_model(
                model, X_val, y_val
            )

            mlflow.sklearn.log_model(
                model,
                name="random_forest",
                input_example=X_train.head(5),
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

            if metrics["f1_score"] > best_f1:
                best_f1 = metrics["f1_score"]
                best_model = model
                best_run = run_name

    # Save the best model
    MODELS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump(
        best_model,
        MODELS_DIR / "random_forest.joblib",
    )

    print("\n--- Best model ---")
    print(f"Configuration: {best_run}")
    print(f"Validation F1-score: {best_f1:.4f}")

    print("\nTraining completed successfully")


if __name__ == "__main__":
    main()
