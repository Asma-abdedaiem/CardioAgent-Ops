
# Shared runtime base
FROM python:3.10-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=10 \
    PIP_RESUME_RETRIES=10

COPY requirements.txt .

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install -r requirements.txt

COPY src/ ./src/

RUN mkdir -p /data /artifacts

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    CARDIO_DATA_ROOT=/data \
    CARDIO_ARTIFACTS_DIR=/artifacts

WORKDIR /app/src

# Testing image: adds test-only dependencies
FROM base AS test

COPY requirements-test.txt /app/requirements-test.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /app/requirements-test.txt

# Production image: no pytest dependencies
FROM base AS production

EXPOSE 8001

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
