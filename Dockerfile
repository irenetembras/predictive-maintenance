# Base Python image
FROM python:3.11-slim

# Install the same uv version used during development
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /bin/

# Environment configuration
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

# Application working directory
WORKDIR /app

# Install locked dependencies
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project

# Copy application source code
COPY predictive_maintenance/ ./predictive_maintenance/

# Install the project
RUN uv sync --locked

# Copy the trained model
COPY models/random_forest.joblib ./models/random_forest.joblib

# Use the project virtual environment
ENV PATH="/app/.venv/bin:$PATH"

# Create a non-root user
RUN useradd --create-home --uid 10001 appuser
USER appuser

# Expose the application port
EXPOSE 8000

# Start FastAPI and Gradio
CMD ["uvicorn", "predictive_maintenance.api:app", "--host", "0.0.0.0", "--port", "8000"]