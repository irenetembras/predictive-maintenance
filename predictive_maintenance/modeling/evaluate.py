
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

MODEL_PATH = Path("models/random_forest.joblib")
TEST_PATH = Path("data/processed/test.csv")
REPORT_PATH = Path("reports/test_metrics.json")

TARGET = "Machine failure"


def main():
    # Load the selected model
    model = joblib.load(MODEL_PATH)

    # Verify the selected configuration
    classifier = model.named_steps["classifier"]

    print("Number of trees:", classifier.n_estimators)
    print("Class weight:", classifier.class_weight)

    assert classifier.n_estimators == 200
    assert classifier.class_weight is None

    # Load the test dataset
    test = pd.read_csv(TEST_PATH)

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    # Generate predictions
    y_pred = model.predict(X_test)

    # Calculate test metrics
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, y_pred
        ),
        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, y_pred, zero_division=0
        ),
    }

    print("\n--- Final Test Results ---")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    matrix = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    )

    print("\nConfusion matrix:")
    print(matrix)

    metrics["confusion_matrix"] = matrix.tolist()

    # Save the evaluation report
    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print(f"\nReport saved to {REPORT_PATH}")
    print("Evaluation completed successfully")


if __name__ == "__main__":
    main()
