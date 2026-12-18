# M4 – Model Serving and APIs

## 1. Objective

Transform the trained Random Forest model into a reusable machine learning service accessible through a REST API, a graphical interface and a Model Context Protocol server.

## 2. Architecture

The three interfaces share the same inference function implemented in `predictive_maintenance/modeling/predict.py`.

- FastAPI: REST API for programmatic access.
- Gradio: graphical user interface mounted within FastAPI.
- MCP: integration with AI agents through the Model Context Protocol.

The trained model is loaded from the DVC-versioned artifact and cached in memory.

## 3. Model and Dataset Documentation

The following documentation has been created:

- `docs/dataset_card.md`
- `docs/model_card.md`

These documents describe the dataset, model configuration, evaluation metrics, intended uses and limitations.

The Model Card also includes disaggregated performance analysis by product quality type.

## 4. FastAPI

The API provides the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | API information |
| GET | /health | Model availability |
| POST | /predict | Machine failure prediction |
| GET | /docs | Swagger documentation |
| GET | /redoc | ReDoc documentation |
| GET | /openapi.json | OpenAPI specification |

Pydantic validates input fields, numerical ranges and categorical values.

Invalid inputs return HTTP 422. Model file unavailability is handled through HTTP 503.

## 5. MCP Server

The MCP server exposes the `predict_machine_failure` tool.

Two communication transports have been implemented and verified locally:

- stdio
- Streamable HTTP

The server reuses the inference function and Pydantic validation schemas.

MCP communication has been tested using the official Python SDK without requiring Node.js or MCP Inspector.

## 6. Gradio

Gradio provides an interactive interface for entering machine operating conditions and displaying the predicted class and estimated failure probability.

The interface is mounted within FastAPI at `/gradio`, simplifying future deployment.

## 7. Automated Testing

A total of 19 new automated tests have been implemented:

- 15 FastAPI tests.
- 4 MCP integration tests.

The full project test suite contains 48 automated tests.

The tests cover valid predictions, invalid inputs, model availability, API documentation and MCP communication.

## 8. Running the Services

Start FastAPI and Gradio:

`uv run --locked fastapi dev predictive_maintenance/api.py`

Swagger:

http://127.0.0.1:8000/docs

Gradio:

http://127.0.0.1:8000/gradio

Start MCP using stdio:

`uv run --locked python -m predictive_maintenance.mcp_server`

Start MCP using Streamable HTTP:

`uv run --locked mcp run predictive_maintenance/mcp_server.py --transport streamable-http`

Test MCP over HTTP from a separate terminal:

`uv run --locked python scripts/test_mcp_http.py`

Run automated tests:

`uv run --locked pytest -v`

## 9. Reproducibility

The DVC pipeline was successfully reproduced after installing the model serving dependencies.

The selected model configuration and final test metrics remained unchanged.

## 10. Limitations

- The model is trained on synthetic data.
- Predicted probabilities are not calibrated.
- The model has limited recall for machine failures.
- The system is not intended for safety-critical industrial decisions.
- Cloud deployment, production security and operational monitoring are addressed in subsequent milestones.
- MCP Inspector was not used because Node.js was unavailable.
- On Windows, long project paths may require configuring a shorter local DVC cache directory.

## 11. Conclusion

The trained machine learning model has been transformed into a reusable service with multiple interfaces, input validation, automated documentation and integration tests.