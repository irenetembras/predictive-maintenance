# M3 – Quality Assurance

## 1. Objective

The objective of this module is to ensure the quality, reliability and reproducibility of the predictive maintenance system through automated code, data and model validation.

## 2. Code Quality

Ruff is used for static code analysis, import organization and code formatting.

Results:
- All linting checks passed.
- All 17 files are correctly formatted.

## 3. Automated Testing with Pytest

A total of 29 automated tests have been implemented:

| Test category | Number of tests |
|---|---:|
| Data preparation | 5 |
| Model training and evaluation | 7 |
| Trained model validation | 4 |
| Data validation | 7 |
| Behavioral model testing | 6 |
| Total | 29 |

All 29 tests passed in the full test suite execution.

Training-related tests are identified using a custom Pytest marker, allowing them to be executed separately from other tests.

## 4. Data Validation with Great Expectations

Great Expectations is used to validate the training, validation and test datasets.

The validation suite includes:
- Column names and structure.
- Missing values.
- Data types.
- Categorical values.
- Numerical ranges.
- Target variable validity.

A total of 22 expectations are evaluated for each dataset, resulting in 66 successful validations.

Data validation is integrated into the DVC pipeline before model training.

## 5. Behavioral Model Testing

The trained Random Forest model is evaluated using three types of behavioral tests:

### Invariance Tests (INV)

Small temperature perturbations are applied to verify prediction stability.

Results: 2/2 tests passed.

### Directional Expectation Tests (DIR)

The predicted probability of machine failure is expected to increase when tool wear increases under elevated torque conditions.

Results: 1/1 test passed.

### Minimum Functionality Tests (MFT)

The model is evaluated on basic operating scenarios:

- Normal operating conditions.
- Power failure.
- Overstrain failure.

Results: 3/3 tests passed.

These scenarios are based on the failure mechanisms described in the AI4I 2020 Predictive Maintenance Dataset.

## 6. Data Validation with Deepchecks

Deepchecks 0.19.1 is used to complement Great Expectations with statistical data validation.

Three validation reports are generated:

| Suite | Passed | Failed | Did not run | Unclassified in console |
|---|---:|---:|---:|---:|
| Data Integrity | 10 | 0 | 1 | 1 |
| Train-Validation | 9 | 0 | 3 | 0 |
| Train-Test | 9 | 0 | 3 | 0 |
| Total | 28 | 0 | 7 | 1 |

No failed conditions were reported.

The checks evaluated include data duplicates, conflicting labels, feature correlations, feature drift, label drift and multivariate drift.

Deepchecks runs in an isolated environment with a dedicated dependency lock file to avoid compatibility conflicts with the main project environment.

Results are exported in HTML and JSON formats and displayed in the terminal.

## 7. Reproducing Quality Checks

Code quality:

`uv run --locked ruff check .`

`uv run --locked ruff format --check .`

Automated testing:

`uv run --locked pytest -v`

Training tests:

`uv run --locked pytest -m training -v`

Tests excluding training:

`uv run --locked pytest -m "not training" -v`

Deepchecks validation:

`uv run --locked --script predictive_maintenance/validate_deepchecks.py`

DVC pipeline status:

`uv run --locked dvc status`

The datasets and trained model must be available locally before running the relevant checks. They can be retrieved through DVC.

## 8. Limitations

- Behavioral tests cover selected scenarios and do not guarantee correct predictions under all operating conditions.
- The model's ability to detect all machine failures remains limited.
- Some Deepchecks checks could not run. The absence of identifier and temporal variables is a likely explanation.
- One Data Integrity check is not classified in the console summary.
- Deepchecks HTML reports encounter a browser rendering issue. Results remain accessible through JSON exports and terminal output.
- Deepchecks is executed independently from the main DVC training pipeline.

## 9. Conclusion

The quality assurance workflow combines static code analysis, automated testing, rule-based data validation, statistical validation and behavioral model testing.

These practices improve the reliability, maintainability and reproducibility of the predictive maintenance system.