# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#     "deepchecks==0.19.1",
#     "numpy==1.26.4",
#     "pandas==2.1.4",
#     "scikit-learn==1.5.2",
#     "setuptools<81",
#     "plotly<6",
# ]
# ///

import json
from pathlib import Path

from deepchecks.tabular import Dataset
from deepchecks.tabular.checks import FeatureDrift
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FEATURES = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]


def detect_drift(reference, current, scenario):
    reference_ds = Dataset(
        reference[FEATURES],
        cat_features=["Type"],
    )

    current_ds = Dataset(
        current[FEATURES],
        cat_features=["Type"],
    )

    check = FeatureDrift(
        numerical_drift_method="KS",
        categorical_drift_method="cramers_v",
    )

    result = check.run(
        train_dataset=reference_ds,
        test_dataset=current_ds,
        with_display=False,
    )

    report = {
        "scenario": scenario,
        "drift_detected": False,
        "features": {},
    }

    print(f"\n--- {scenario} ---")

    for feature, values in result.value.items():
        score = float(values["Drift score"])
        threshold = 0.2 if feature == "Type" else 0.1
        drift = score >= threshold

        report["features"][feature] = {
            "drift_score": score,
            "method": values["Method"],
            "threshold": threshold,
            "drift": drift,
        }

        if drift:
            report["drift_detected"] = True

        print(f"{feature}: score={score:.6f}, drift={drift}")

    print(f"Overall drift: {report['drift_detected']}")

    return report


def main():
    train = pd.read_csv(ROOT / "data/processed/train.csv")

    validation = pd.read_csv(ROOT / "data/processed/val.csv")

    baseline = detect_drift(train, validation, "Baseline")

    shifted = validation.copy()
    shifted["Air temperature"] += 3
    shifted["Torque"] += 10

    drift = detect_drift(train, shifted, "Simulated drift")

    report_dir = ROOT / "reports/drift"
    report_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "baseline": baseline,
        "simulated_drift": drift,
    }

    output = report_dir / "deepchecks_drift.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    main()
