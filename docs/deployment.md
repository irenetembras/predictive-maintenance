# M5 – Deployment and CI/CD

## 1. Objective

The objective of this milestone is to transform the machine learning application into a reproducible, containerized and cloud-deployed system, supported by automated integration and deployment pipelines.

## 2. Docker

The application is packaged into a Docker image using a custom Dockerfile.

The main characteristics are:

- Python 3.11 slim base image.
- uv 0.13.10 for dependency management.
- Locked dependencies using `uv.lock`.
- Layered dependency installation to improve build caching.
- Inclusion of the trained Random Forest model.
- Execution as a non-root user (`appuser`, UID 10001).
- FastAPI served through Uvicorn.
- Exclusion of unnecessary files and credentials through `.dockerignore`.

The Docker image was successfully built and tested locally.

Image name: `predictive-maintenance:1.0`

Initial disk usage: 1.87 GB.

The image includes both development and inference dependencies to preserve the existing reproducible environment.

## 3. Docker Compose

Docker Compose orchestrates two independent services sharing the same Docker image.

| Service | Host port | Function |
|---|---:|---|
| API | 8000 | FastAPI and Gradio |
| MCP | 8001 | MCP Streamable HTTP |

Both services are connected through the default Docker Compose network.

The API service includes a health check that verifies model availability.

Start the services:

`docker compose up -d --build --wait`

Inspect the services:

`docker compose ps`

Stop the services:

`docker compose down`

## 4. Continuous Integration

Continuous Integration is implemented through GitHub Actions in `.github/workflows/ci.yml`.

The workflow is triggered by pushes, pull requests and manual execution.

The pipeline performs:

1. Repository checkout.
2. Python and uv configuration.
3. Locked dependency installation.
4. Ruff code quality checks.
5. Ruff formatting checks.
6. DVC artifact retrieval.
7. DVC pipeline status inspection.
8. Automated testing with Pytest.
9. Docker Compose configuration validation.
10. Docker image construction.
11. Container startup.
12. API health verification.
13. MCP integration testing.
14. Container log collection and cleanup.

All integration checks were successfully completed in an independent Ubuntu environment.

The first successful CI execution took 1 minute and 52 seconds.

## 5. Automated DVC Authentication

A dedicated Google Cloud service account was created to allow GitHub Actions to retrieve DVC artifacts without interactive authentication.

The service account has read-only access to the Google Drive storage folder.

Its credentials are stored securely as a GitHub Actions secret.

The local development environment continues to use its existing OAuth authentication mechanism.

## 6. Container Registry

Docker images are published to GitHub Container Registry (GHCR).

Registry:

`ghcr.io/irenetembras/predictive-maintenance`

Images are tagged using:

- The corresponding Git commit SHA.
- The `latest` tag.

Commit-specific tags improve traceability between source code and deployed artifacts.

## 7. Cloud Deployment

The FastAPI and Gradio application is deployed on Render using the Docker image published to GHCR.

The deployed service provides:

- REST API.
- Swagger documentation.
- Interactive Gradio interface.
- Health endpoint.
- Machine failure predictions.

The cloud deployment was successfully completed and manually verified.

The MCP service has been validated locally and in CI but is not currently exposed as a public cloud service.

## 8. Continuous Deployment

Continuous Deployment is configured through a Render Deploy Hook.

After a push to the main branch:

1. GitHub Actions executes all integration checks.
2. The validated Docker image is published to GHCR.
3. GitHub Actions triggers the Render Deploy Hook.
4. Render deploys the image associated with the corresponding Git commit.

The deployment hook is stored as a GitHub Actions secret.

Automatic deployment is restricted to the main branch to prevent experimental changes from being deployed.

The first automatic deployment from main remains to be verified.

## 9. Validation Results

- Docker image successfully constructed.
- Non-root execution verified.
- FastAPI container successfully tested.
- MCP container successfully tested.
- Docker Compose services successfully tested.
- DVC artifacts retrieved automatically in GitHub Actions.
- All 48 automated tests passed in CI.
- Docker image published to GHCR.
- Cloud deployment successfully completed.
- Cloud application manually verified.

The MCP prediction test returned the same failure classification and estimated probability of 0.595 as the original development environment.

## 10. Limitations and Future Improvements

- The Render free instance spins down after inactivity, introducing cold-start latency.
- Cloud resources are limited by the free hosting plan.
- The Docker image includes dependencies that are not strictly necessary for inference.
- The MCP service is currently available locally rather than through a public deployment.
- The public application is intended for academic demonstration and does not implement production-grade authentication.
- Registry and service account credentials require appropriate rotation and lifecycle management.
- Operational monitoring, load testing and data drift detection are addressed in M6.

## 11. Conclusion

The machine learning application has been successfully containerized, integrated into an automated CI pipeline and deployed to the cloud.

The deployment architecture supports reproducibility, portability, automated testing and versioned delivery of machine learning services.