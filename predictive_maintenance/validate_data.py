import json
from pathlib import Path

import great_expectations as gx
from great_expectations.core.run_identifier import RunIdentifier
import pandas as pd

from predictive_maintenance.features import FEATURES, TARGET

PROCESSED_DATA_DIR = Path("data/processed")
VALIDATION_REPORT_PATH = Path("reports/data_validation.json")

EXPECTED_COLUMNS = FEATURES + [TARGET]

NUMERIC_RANGES = {
    "Air temperature": (280, 320),
    "Process temperature": (290, 330),
    "Rotational speed": (1, 4000),
    "Torque": (0, 100),
    "Tool wear": (0, 300),
}

EXPECTED_TYPES = {
    "Type": "str",
    "Air temperature": "float64",
    "Process temperature": "float64",
    "Rotational speed": "int64",
    "Torque": "float64",
    "Tool wear": "int64",
    "Machine failure": "int64",
}


def create_expectation_suite(context):
    """Create the data quality expectation suite."""

    suite = context.suites.add(gx.ExpectationSuite(name="maintenance_suite"))

    # Validate dataset structure
    suite.add_expectation(
        gx.expectations.ExpectTableColumnsToMatchOrderedList(
            column_list=EXPECTED_COLUMNS,
        )
    )

    # Check for missing values
    for column in EXPECTED_COLUMNS:
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToNotBeNull(
                column=column,
            )
        )

    # Validate categorical feature
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="Type",
            value_set=["L", "M", "H"],
        )
    )

    # Validate target variable
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column=TARGET,
            value_set=[0, 1],
        )
    )

    # Validate numerical ranges
    for column, (minimum, maximum) in NUMERIC_RANGES.items():
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeBetween(
                column=column,
                min_value=minimum,
                max_value=maximum,
            )
        )

        # Validate column data types
    for column, expected_type in EXPECTED_TYPES.items():
        suite.add_expectation(
            gx.expectations.ExpectColumnTypeToBe(
                column=column,
                type_=expected_type,
            )
        )

    return suite


def main():
    VALIDATION_REPORT_PATH.unlink(missing_ok=True)
    # Create Data Context
    context = gx.get_context(mode="ephemeral")

    # Configure Data Docs
    docs_path = Path("reports/data_quality").resolve()

    context.add_data_docs_site(
        site_name="maintenance_docs",
        site_config={
            "class_name": "SiteBuilder",
            "site_index_builder": {"class_name": "DefaultSiteIndexBuilder"},
            "store_backend": {
                "class_name": "TupleFilesystemStoreBackend",
                "base_directory": str(docs_path),
            },
        },
    )

    # Create Data Source
    data_source = context.data_sources.add_pandas(name="predictive_maintenance_source")

    # Create Data Asset
    data_asset = data_source.add_dataframe_asset(name="maintenance_dataset")

    # Create Batch Definition
    batch_definition = data_asset.add_batch_definition_whole_dataframe("maintenance_batch")

    # Create Expectation Suite
    suite = create_expectation_suite(context)

    # Create Validation Definition
    validation_definition = context.validation_definitions.add(
        gx.ValidationDefinition(
            name="maintenance_validation",
            data=batch_definition,
            suite=suite,
        )
    )

    # Create Checkpoint
    checkpoint = context.checkpoints.add(
        gx.Checkpoint(
            name="maintenance_checkpoint",
            validation_definitions=[validation_definition],
            actions=[
                gx.checkpoint.actions.UpdateDataDocsAction(
                    name="update_data_docs",
                    site_names=["maintenance_docs"],
                )
            ],
        )
    )

    all_valid = True

    # Execute the Checkpoint for each dataset
    for dataset_name in ["train", "val", "test"]:
        print(f"\n--- Validating {dataset_name} dataset ---")

        df = pd.read_csv(PROCESSED_DATA_DIR / f"{dataset_name}.csv")

        result = checkpoint.run(
            batch_parameters={"dataframe": df},
            run_id=RunIdentifier(run_name=dataset_name),
        )

        print(f"Number of rows: {len(df)}")
        print(f"Success: {result.success}")

        if not result.success:
            all_valid = False

    print(f"\nData Docs saved to: {docs_path}")

    if not all_valid:
        raise ValueError("Data validation failed")

    # Save the validation report
    report = {
        "success": True,
        "datasets_validated": 3,
        "expectations_per_dataset": len(suite.expectations),
        "total_expectations": 3 * len(suite.expectations),
    }

    VALIDATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with VALIDATION_REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nAll datasets passed data validation successfully")


if __name__ == "__main__":
    main()
