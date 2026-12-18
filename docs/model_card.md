# Model Card — Predictive Maintenance Random Forest

## 1. Model Details

- **Developer:** Irene Tembrás Díaz
- **Project:** Predictive Maintenance — Software Engineering for AI-enabled Systems
- **Year:** 2026
- **Model type:** Random Forest Classifier
- **Framework:** Scikit-learn
- **Model artifact:** `models/random_forest.joblib`
- **Task:** Binary machine failure classification

### Model configuration

| Parameter | Value |
|---|---|
| Number of estimators | 200 |
| Class weight | None |
| Random state | 42 |
| Categorical preprocessing | One-hot encoding |
| Numerical preprocessing | Passthrough |

The preprocessing and classification components are encapsulated in a Scikit-learn Pipeline.

Multiple model configurations were evaluated using MLflow. The final model was selected according to its validation F1-score.

The model artifact is versioned using DVC.

## 2. Intended Use

### Primary intended uses

- Machine failure prediction using industrial operating data.
- Educational experiments in predictive maintenance.
- Demonstration of reproducible MLOps workflows.
- Integration with prediction APIs and monitoring systems.

### Primary intended users

Students, researchers and developers interested in machine learning engineering and predictive maintenance.

### Out-of-scope uses

- Autonomous safety-critical industrial decisions.
- Replacement of professional maintenance inspections.
- Prediction of remaining useful life.
- Prediction of the exact time of a future failure.

## 3. Factors

Relevant factors that may influence model performance include:

- Machine or product quality type.
- Air temperature.
- Process temperature.
- Rotational speed.
- Torque.
- Tool wear.

The categorical Type variable (L, M and H) is used as the primary factor for disaggregated model evaluation.

## 4. Metrics

The following metrics are used:

- Accuracy.
- Balanced accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.

Due to the highly imbalanced target distribution, accuracy alone is insufficient to evaluate model performance.

F1-score is used for model selection because it balances precision and recall. Balanced accuracy accounts for performance across both target classes.

Recall is particularly important because undetected failures can have significant operational consequences.

Predictions use the classifier's default decision rule. No custom classification threshold has been optimized.

Evaluation is performed on a held-out test set. Confidence intervals and cross-validation estimates are not reported.

## 5. Evaluation Data

The model is evaluated using the AI4I 2020 Predictive Maintenance Dataset.

The held-out test set contains 1,500 observations:

- No failure: 1,449.
- Failure: 51.

The test dataset was obtained using stratified splitting with random seed 42.

The same preprocessing pipeline fitted during training is applied during inference.

Further information is available in `docs/dataset_card.md`.

## 6. Training Data

The original dataset contains 10,000 synthetic industrial observations.

The dataset is divided into:

| Split | Samples | Percentage |
|---|---:|---:|
| Training | 7,000 | 70% |
| Validation | 1,500 | 15% |
| Test | 1,500 | 15% |

Six input features are used:

- Type.
- Air temperature.
- Process temperature.
- Rotational speed.
- Torque.
- Tool wear.

Identifiers and failure-specific labels are excluded from the input features to reduce the risk of target leakage.

The training and validation datasets are versioned using DVC.

## 7. Quantitative Analyses

### Overall test performance

| Metric | Value |
|---|---:|
| Accuracy | 0.9800 |
| Balanced accuracy | 0.7343 |
| Precision | 0.8889 |
| Recall | 0.4706 |
| F1-score | 0.6154 |

### Confusion matrix

| Actual / Predicted | No failure | Failure |
|---|---:|---:|
| No failure | 1446 | 3 |
| Failure | 27 | 24 |

### Performance by Type

| Type | Samples | Actual failures | F1-score | Recall |
|---|---:|---:|---:|---:|
| L | 885 | 26 | 0.7660 | 0.6923 |
| M | 472 | 20 | 0.4000 | 0.2500 |
| H | 143 | 5 | 0.3333 | 0.2000 |

The model achieves substantially better performance for Type L.

Performance differences may be influenced by the distribution and representation of the different types. However, the available results do not establish a causal relationship.

Results for Type H should be interpreted cautiously due to the small number of positive examples.

Intersectional analyses across multiple factors have not been performed.

### Behavioral testing

- Invariance tests: 2/2 passed.
- Directional expectation tests: 1/1 passed.
- Minimum functionality tests: 3/3 passed.

## 8. Ethical Considerations

Although the dataset does not contain identified personal information, incorrect predictions may have operational and safety consequences.

False negatives may result in undetected machine failures.

False positives may lead to unnecessary maintenance interventions and operational costs.

Risk mitigation measures include:

- Automated data validation.
- Behavioral model testing.
- Reproducible training and evaluation.
- Documentation of model limitations.
- Disaggregated performance evaluation.

Human supervision is required for decisions involving real industrial equipment.

## 9. Caveats and Recommendations

- The model is trained on synthetic data.
- Generalization to real industrial environments has not been established.
- The target variable is highly imbalanced.
- The model misses 27 of the 51 actual failures in the test dataset.
- Performance varies considerably across machine types.
- The model has not undergone probability calibration or decision threshold optimization.
- Behavioral tests cover selected scenarios rather than all possible operating conditions.
- The model should not be used as the sole mechanism for safety-critical decisions.

Future improvements may include threshold optimization, probability calibration, improved minority-class detection and evaluation using real industrial data.

Model performance and input data distributions should be monitored after deployment.

## References

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/601/ai4i

Mitchell et al. (2019), Model Cards for Model Reporting:

https://arxiv.org/abs/1810.03993

Project documentation:

- `docs/dataset_card.md`
- `docs/quality_assurance.md`