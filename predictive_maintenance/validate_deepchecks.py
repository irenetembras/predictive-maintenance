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

from pathlib import Path

from deepchecks.tabular import Dataset
from deepchecks.tabular.suites import data_integrity, train_test_validation
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports" / "deepchecks"

TARGET = "Machine failure"


def load_dataset(split):
    """Load a processed dataset for Deepchecks validation."""
    df = pd.read_csv(DATA_DIR / f"{split}.csv")

    return Dataset(
        df,
        label=TARGET,
        cat_features=["Type"],
    )


def main():
    """Run Deepchecks data validation suites."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train_ds = load_dataset("train")
    val_ds = load_dataset("val")
    test_ds = load_dataset("test")

    # DATA INTEGRITY SUITE
    print("\nRunning Data Integrity Suite...")

    integrity_result = data_integrity().run(train_ds)

    integrity_result.save_as_html(
        str(REPORT_DIR / "data_integrity_report.html"),
        as_widget=False,
    )
    # TRAIN-VALIDATION SUITE
    print("\nRunning Train-Validation Suite...")

    val_result = train_test_validation().run(
        train_dataset=train_ds,
        test_dataset=val_ds,
    )

    val_result.save_as_html(
        str(REPORT_DIR / "train_validation_report.html"),
        as_widget=False,
    )

    # TRAIN-TEST SUITE
    print("\nRunning Train-Test Validation Suite...")

    test_result = train_test_validation().run(
        train_dataset=train_ds,
        test_dataset=test_ds,
    )

    test_result.save_as_html(
        str(REPORT_DIR / "train_test_report.html"),
        as_widget=False,
    )
    # Export validation results without interactive widgets
    results = {
        "data_integrity": integrity_result,
        "train_validation": val_result,
        "train_test": test_result,
    }

    for name, result in results.items():
        print(f"\n===== {name.upper()} =====")

        print("\nPASSED:")
        for check in result.get_passed_checks():
            print(f"  - {check.get_header()}")

        print("\nDID NOT PASS:")
        for check in result.get_not_passed_checks():
            print(f"  - {check.get_header()}")
            for condition in check.conditions_results:
                print(f"    {condition}")

        print("\nDID NOT RUN:")
        for check in result.get_not_ran_checks():
            print(f"  - {check.get_header()}")

        json_path = REPORT_DIR / f"{name}.json"
        json_path.write_text(
            result.to_json(with_display=False),
            encoding="utf-8",
        )

    print("\nDeepchecks analysis completed.")
    print(f"Reports saved to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
