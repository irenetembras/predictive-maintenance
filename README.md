
# A11 — Predictive Maintenance

**Software Engineering for AI-Enabled Systems (SEAES)**  
Università degli Studi di Bari Aldo Moro  
Academic Year 2026–2027  
**Author:** Irene Tembras

## 1. Project Overview

This project implements a reproducible, testable, deployable and monitored machine failure classification system using the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).

The main objective is to demonstrate the complete engineering lifecycle of an AI-enabled system, rather than exclusively optimizing predictive performance.

The system uses a Random Forest classifier and provides predictions through a REST API, a Gradio graphical interface and an MCP server.

The web application is deployed on Render, while the local Docker Compose environment also supports resource-level and model-level monitoring.

## 2. Project Milestones

The following sections summarize the implementation of each project milestone and provide links to the relevant files for assessment.

### M1 — Inception

The project addresses predictive maintenance as a binary classification problem, predicting whether a machine is likely to fail based on its operating conditions.

The ML Canvas defines the problem, intended users, input and output data, value proposition and potential risks.

The AI4I 2020 dataset contains 10,000 synthetic observations, including 339 machine failures (3.39%).

Six input features were selected:

- Product quality type.
- Air temperature.
- Process temperature.
- Rotational speed.
- Torque.
- Tool wear.

Identifiers and failure-specific indicators were excluded to prevent inappropriate information leakage.

#### Relevant files

- [ML Canvas](docs/ml_canvas.md)
- [Dataset Card](docs/dataset_card.md)
- [Feature preparation](predictive_maintenance/features.py)
- [Dataset DVC pointer](data/raw/ai4i2020.csv.dvc)

### M2 — Reproducibility

The project follows a Cookiecutter Data Science-inspired directory structure.

The following tools were used to ensure reproducibility:

- **Git and GitHub:** source code versioning.
- **uv:** dependency management and environment reproducibility.
- **DVC:** dataset, model and pipeline versioning.
- **Google Drive:** remote DVC storage.
- **MLflow:** experiment tracking and model management.

The dataset was divided into stratified training, validation and test sets using a fixed random seed of 42.

| Dataset | Observations | Percentage |
| --- | ---: | ---: |
| Training | 7,000 | 70% |
| Validation | 1,500 | 15% |
| Test | 1,500 | 15% |

The reproducible DVC pipeline contains four stages:

```mermaid
flowchart LR
    A[Raw Dataset] --> B[Prepare]
    B --> C[Validate]
    C --> D[Train]
    D --> E[Evaluate]
    E --> F[Test Metrics]
```

A Dummy Classifier and four Random Forest configurations were evaluated using the validation dataset.

| Model | Accuracy | Balanced Accuracy | F1-score |
| --- | ---: | ---: | ---: |
| Dummy Classifier | 0.9660 | 0.5000 | 0.0000 |
| RF 100 Balanced | 0.9753 | 0.7791 | 0.6105 |
| RF 100 None | 0.9780 | 0.7427 | 0.6024 |
| RF 200 Balanced | 0.9753 | 0.7791 | 0.6105 |
| RF 200 None | 0.9793 | 0.7623 | 0.6353 |

The Random Forest with 200 trees and no class weighting was selected according to its validation F1-score.

All experiments were tracked using MLflow.

#### Relevant files

- [Project configuration](pyproject.toml)
- [Locked dependencies](uv.lock)
- [DVC pipeline](dvc.yaml)
- [DVC pipeline lock](dvc.lock)
- [Training script](predictive_maintenance/modeling/train.py)
- [Evaluation script](predictive_maintenance/modeling/evaluate.py)
- [Final test metrics](reports/test_metrics.json)

### M3 — Quality Assurance

Quality assurance was implemented at data, model and software levels.

**Great Expectations** was used to validate:

- Dataset structure.
- Missing values.
- Data types.
- Categorical values.
- Numerical ranges.

A total of 66 expectations were successfully evaluated across the training, validation and test datasets.

**Deepchecks** was used to perform additional data integrity, distribution and train-test validation checks.

**Pytest** was used to implement automated tests covering data preparation, model training, predictions, behavioral properties and input validation.

**Ruff** was used for code quality and formatting.

The final project includes 51 successfully executed automated tests, including the serving and monitoring tests introduced in later milestones.

#### Relevant files

- [Quality Assurance documentation](docs/quality_assurance.md)
- [Great Expectations validation](predictive_maintenance/validate_data.py)
- [Data validation results](reports/data_validation.json)
- [Deepchecks validation](predictive_maintenance/validate_deepchecks.py)
- [Deepchecks dependency lock](predictive_maintenance/validate_deepchecks.py.lock)
- [Automated tests](tests/)

### M4 — Model Serving

The trained model was exposed through three different interfaces:

#### REST API

FastAPI provides the following endpoints:

| Endpoint | Description |
| --- | --- |
| `/` | Application information |
| `/health` | Service health check |
| `/predict` | Machine failure prediction |
| `/docs` | Interactive API documentation |

Pydantic validates input data and prediction responses.

#### Graphical User Interface

A Gradio interface allows users to introduce machine operating conditions and obtain:

- Predicted machine failure status.
- Estimated failure probability.

#### MCP Server

An MCP server exposes the machine failure prediction functionality as a tool that can be used by compatible AI applications.

The server supports local stdio communication and containerized streamable HTTP communication.

A Model Card documents the model characteristics, evaluation results, intended use and limitations.

#### Relevant files

- [Model Serving documentation](docs/model_serving.md)
- [Model Card](docs/model_card.md)
- [FastAPI application](predictive_maintenance/api.py)
- [Pydantic schemas](predictive_maintenance/schemas.py)
- [Gradio interface](predictive_maintenance/gui.py)
- [MCP server](predictive_maintenance/mcp_server.py)
- [API tests](tests/test_api.py)
- [MCP tests](tests/test_mcp.py)

### M5 — Deployment

The application was containerized using Docker to ensure consistent execution across different environments.

Docker Compose manages the API and MCP services, as well as the optional monitoring infrastructure introduced in M6.

GitHub Actions implements a CI/CD pipeline that performs:

1. Dependency installation.
2. Code quality and formatting checks.
3. DVC artifact restoration.
4. Automated testing.
5. Docker image building.
6. API and MCP integration tests.
7. Image publication to GitHub Container Registry.
8. Automatic deployment to Render.

Image publication and deployment are performed after successful validation of the main branch.

```mermaid
flowchart LR
    A[GitHub] --> B[GitHub Actions]
    B --> C[Tests and Validation]
    C --> D[Docker Build]
    D --> E[GHCR]
    E --> F[Render]
```

The final deployment was successfully verified on 20 December 2026.

The deployed Gradio interface returned the expected failure classification with an estimated failure probability of 59.5% for the demonstration input.

Sensitive credentials are managed through GitHub Actions secrets and are not stored in the repository.

#### Relevant files

- [Deployment documentation](docs/deployment.md)
- [Dockerfile](Dockerfile)
- [Docker Compose configuration](compose.yaml)
- [Docker exclusions](.dockerignore)
- [CI/CD workflow](.github/workflows/ci.yml)
- [GitHub Actions executions](https://github.com/irenetembras/predictive-maintenance/actions)
- [MCP HTTP integration test](scripts/test_mcp_http.py)

### M6 — Monitoring

Two levels of monitoring were implemented: resource-level monitoring and model-level monitoring.

#### Resource-Level Monitoring

**Better Stack (Better Uptime)** monitors the availability of the publicly deployed application's health endpoint.

**Locust** was used to evaluate API performance under different levels of concurrent traffic.

| Metric | 10 users | 50 users |
| --- | ---: | ---: |
| Total requests | 260 | 406 |
| Failed requests | 0 | 0 |
| Average response time | 323 ms | 5,245 ms |
| P95 response time | 720 ms | 7,100 ms |
| Requests per second | 4.37 | 6.77 |

Both experiments completed without failed requests. However, the increase in response time under higher concurrency suggests potential performance saturation.

**Prometheus** collects application and process metrics.

**Grafana** provides an automatically provisioned dashboard containing six panels:

- API availability.
- HTTP requests per second.
- P95 prediction latency.
- HTTP error rate.
- CPU usage.
- Resident memory consumption.

The monitoring dashboard was successfully validated during a Locust load test.

#### Model-Level Monitoring

Alibi Detect and Deepchecks were used to evaluate data drift.

The training dataset was used as the reference distribution. Two scenarios were evaluated:

- Baseline: original validation dataset.
- Simulated drift: air temperature increased by 3 K and torque increased by 10 Nm.

Alibi Detect uses statistical hypothesis tests with Bonferroni correction.

Deepchecks calculates feature-level drift scores.

| Feature | Baseline score | Simulated drift score | Drift detected |
| --- | ---: | ---: | --- |
| Type | 0.0000 | 0.0000 | No |
| Air temperature | 0.0229 | 0.4994 | Yes |
| Process temperature | 0.0223 | 0.0223 | No |
| Rotational speed | 0.0211 | 0.0211 | No |
| Torque | 0.0259 | 0.3632 | Yes |
| Tool wear | 0.0192 | 0.0192 | No |

Both tools identified the two modified features without detecting drift in the remaining features.

The experiments were performed using isolated and locked dependency environments.

#### Relevant files

- [Monitoring documentation](docs/monitoring.md)
- [Locust workload](locustfile.py)
- [Load testing results](reports/load_testing/)
- [Prometheus configuration](monitoring/prometheus.yml)
- [Grafana configuration and dashboards](monitoring/grafana/)
- [Alibi Detect script](scripts/detect_drift.py)
- [Deepchecks drift script](scripts/deepchecks_drift.py)
- [Data drift results](reports/drift/)
- [Monitoring tests](tests/test_monitoring.py)

## 3. Final Model Results

The selected Random Forest was evaluated on the independent test dataset.

| Metric | Result |
| --- | ---: |
| Accuracy | 0.9800 |
| Balanced Accuracy | 0.7343 |
| Precision | 0.8889 |
| Recall | 0.4706 |
| F1-score | 0.6154 |

### Confusion Matrix

| | Predicted No Failure | Predicted Failure |
| --- | ---: | ---: |
| Actual No Failure | 1446 | 3 |
| Actual Failure | 27 | 24 |

The model correctly identifies 24 of the 51 machine failures in the test dataset.

Due to the significant class imbalance, accuracy alone is not sufficient to evaluate predictive performance. F1-score, recall and balanced accuracy provide additional information.

The model was successfully reproduced after completing all six milestones, maintaining the same evaluation results.

## 4. Installation and Reproducibility

### Requirements

- Python 3.11
- uv
- Git
- Docker and Docker Compose
- Authorized access to the DVC remote storage

### Install Dependencies

```bash
uv sync --locked
```

### Download Data and Model Artifacts

Authorized access to the Google Drive DVC remote must be configured separately.

```bash
uv run --locked dvc pull
```

### Start MLflow

```bash
uv run --locked mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

### Reproduce the Pipeline

With MLflow running in a separate terminal:

```bash
uv run --locked dvc repro
uv run --locked dvc status
```

### Run Automated Tests

```bash
uv run --locked pytest -q
```

Expected result: 51 passed.

### Check Code Quality

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
```

### Run the Containerized Application

After restoring the DVC artifacts:

```bash
docker compose up -d --build
```

### Run the Application with Monitoring

```bash
docker compose --profile monitoring up -d --build
```

| Service | Local URL |
| --- | --- |
| FastAPI | http://127.0.0.1:8000 |
| Swagger | http://127.0.0.1:8000/docs |
| Health Check | http://127.0.0.1:8000/health |
| Gradio | http://127.0.0.1:8000/gradio |
| MCP | http://127.0.0.1:8001/mcp |
| MLflow | http://127.0.0.1:5000 |
| Prometheus | http://127.0.0.1:9090 |
| Grafana | http://127.0.0.1:3000 |

### Reproduce Data Drift Experiments

```bash
uv run --locked --script scripts/detect_drift.py
uv run --locked --script scripts/deepchecks_drift.py
```

### Stop the Containers

```bash
docker compose --profile monitoring down
```

## 5. Limitations and Future Improvements

The main limitations of the current implementation are:

- The dataset is synthetic and may not fully represent real industrial environments.
- The model has limited recall for machine failures.
- Predictions represent estimated risks and should not replace industrial safety systems or maintenance professionals.
- The Render free-tier service may experience cold starts.
- Prometheus, Grafana and MCP are currently available in the local deployment.
- Data drift experiments are performed offline using simulated distribution changes.
- Continuous production drift detection and automatic retraining have not been implemented.
- Production-grade authentication and additional performance optimization would be required for real industrial deployment.

## 6. Conclusion

This project demonstrates the complete engineering lifecycle of an AI-enabled predictive maintenance system.

The implementation integrates reproducibility, experiment tracking, quality assurance, model serving, containerization, continuous integration and deployment, resource monitoring and data drift detection.

All six project milestones were implemented and validated. The final system maintains reproducible model results, passes all 51 automated tests and has been successfully deployed to a cloud environment.

## 7. References

- [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- [DVC](https://dvc.org/)
- [MLflow](https://mlflow.org/)
- [Great Expectations](https://greatexpectations.io/)
- [Deepchecks](https://www.deepchecks.com/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Gradio](https://www.gradio.app/)
- [Model Context Protocol](https://modelcontextprotocol.io/)
- [Docker](https://www.docker.com/)
- [GitHub Actions](https://github.com/features/actions)
- [Render](https://render.com/)
- [Better Stack](https://betterstack.com/)
- [Locust](https://locust.io/)
- [Prometheus](https://prometheus.io/)
- [Grafana](https://grafana.com/)
- [Alibi Detect](https://github.com/SeldonIO/alibi-detect)

### Live Demo

- [Gradio application](https://predictive-maintenance-tjpq.onrender.com/gradio)
- [FastAPI documentation](https://predictive-maintenance-tjpq.onrender.com/docs)
- [Health check](https://predictive-maintenance-tjpq.onrender.com/health)
