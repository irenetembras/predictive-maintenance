# Dataset Card — AI4I 2020 Predictive Maintenance

## 1. Dataset Overview

- **Name:** AI4I 2020 Predictive Maintenance Dataset
- **Source:** UCI Machine Learning Repository
- **Year:** 2020
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Task:** Binary classification
- **Domain:** Industrial predictive maintenance
- **Instances:** 10,000
- **Original columns:** 14

Source: https://archive.ics.uci.edu/dataset/601/ai4i

The dataset contains synthetic observations designed to represent industrial operating conditions and machine failure mechanisms.

## 2. Dataset Structure

The following six input features are used in this project:

| Feature | Type | Unit |
|---|---|---|
| Type | Categorical | L, M, H |
| Air temperature | Numerical | K |
| Process temperature | Numerical | K |
| Rotational speed | Numerical | rpm |
| Torque | Numerical | Nm |
| Tool wear | Numerical | min |

The target variable is `Machine failure`:

- 0: No machine failure.
- 1: Machine failure.

Identifiers and individual failure-type labels are excluded from the model inputs to avoid introducing irrelevant information or target leakage.

## 3. Dataset Distribution

The dataset is highly imbalanced:

| Class | Samples | Percentage |
|---|---:|---:|
| No failure | 9,661 | 96.61% |
| Failure | 339 | 3.39% |
| Total | 10,000 | 100% |

This imbalance motivates the use of F1-score, recall and balanced accuracy alongside conventional accuracy.

## 4. Data Preparation

The preparation pipeline includes:

- Selection of relevant input features.
- Removal of identifiers and failure-specific labels.
- Standardization of column names.
- Stratified data splitting.
- One-hot encoding of categorical features within the model pipeline.

The dataset is divided using a fixed random seed of 42.

| Split | Samples | Percentage |
|---|---:|---:|
| Training | 7,000 | 70% |
| Validation | 1,500 | 15% |
| Test | 1,500 | 15% |

Stratification preserves the target class distribution across the three subsets.

## 5. Data Quality

Data quality is evaluated using Great Expectations, Deepchecks and automated Pytest tests.

Great Expectations validates column structure, data types, missing values, categorical values, numerical ranges and target validity.

Deepchecks evaluates statistical properties, data integrity and distribution differences between dataset partitions.

Results:

- 66 Great Expectations validations passed.
- 28 Deepchecks checks passed.
- No failed Deepchecks conditions were reported.
- Seven Deepchecks checks did not run.
- One check was not classified in the console output.

Further details are available in `docs/quality_assurance.md`.

## 6. Intended Use

The dataset is intended for educational and experimental applications involving:

- Predictive maintenance.
- Machine failure classification.
- Machine learning evaluation.
- MLOps pipeline development.
- Data quality and reproducibility experiments.

## 7. Limitations and Ethical Considerations

- The data is synthetic rather than collected from real industrial equipment.
- The target distribution is highly imbalanced.
- The dataset does not represent every possible industrial failure mechanism.
- Generalization to real production environments has not been established.
- The processed dataset does not include explicit temporal variables.
- The dataset contains no identified personal information.

Models trained on this dataset should not be used as the sole basis for safety-critical industrial decisions.

## 8. Versioning and Reproducibility

The original and processed datasets are versioned using DVC.

The data preparation process is integrated into the reproducible DVC pipeline, and dataset artifacts are stored in remote Google Drive storage.

To retrieve the versioned artifacts:

`uv run --locked dvc pull`

To reproduce the pipeline:

`uv run --locked dvc repro`

The required training services, including MLflow, must be available when reproducing the training stage.