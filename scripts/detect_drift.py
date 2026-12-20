# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#     "alibi-detect==0.13.0",
#     "numpy==1.26.4",
#     "pandas==2.1.4",
# ]
# ///

import json
from pathlib import Path

from alibi_detect.cd import TabularDrift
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


def prepare_data(df):
    data = df[FEATURES].copy()
    data["Type"] = data["Type"].map({"L": 0, "M": 1, "H": 2})

    return data.to_numpy(dtype="float64")


def detect_drift(detector, data, scenario):
    result = detector.predict(
        prepare_data(data),
        drift_type="batch",
        return_p_val=True,
        return_distance=True,
    )["data"]

    threshold = float(result["threshold"])

    report = {
        "scenario": scenario,
        "samples": len(data),
        "drift_detected": bool(result["is_drift"]),
        "threshold": threshold,
        "features": {},
    }

    print(f"\n--- {scenario} ---")
    print(f"Drift detected: {report['drift_detected']}")
    print(f"Threshold: {threshold:.6f}")

    for i, feature in enumerate(FEATURES):
        p_value = float(result["p_val"][i])

        report["features"][feature] = {
            "p_value": p_value,
            "distance": float(result["distance"][i]),
            "drift": p_value < threshold,
        }

        print(f"{feature}: p-value={p_value:.6e}, drift={p_value < threshold}")

    return report


def main():
    train = pd.read_csv(ROOT / "data/processed/train.csv")

    validation = pd.read_csv(ROOT / "data/processed/val.csv")

    detector = TabularDrift(
        prepare_data(train),
        p_val=0.05,
        categories_per_feature={0: 3},
        correction="bonferroni",
    )

    # Scenario 1: original validation data
    baseline = detect_drift(
        detector,
        validation,
        "Baseline",
    )

    # Scenario 2: simulated distribution shift
    shifted = validation.copy()

    shifted["Air temperature"] = shifted["Air temperature"] + 3

    shifted["Torque"] = shifted["Torque"] + 10

    drift = detect_drift(
        detector,
        shifted,
        "Simulated drift",
    )

    report_dir = ROOT / "reports/drift"
    report_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "reference_samples": len(train),
        "significance_level": 0.05,
        "correction": "bonferroni",
        "baseline": baseline,
        "simulated_drift": drift,
    }

    output = report_dir / "alibi_drift.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    main()
