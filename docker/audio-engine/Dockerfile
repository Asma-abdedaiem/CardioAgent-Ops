# ================================
# Service 3: audio-engine
# Build context: ./audio_engine  (see docker-compose.yml)
# ================================
FROM python:3.10-slim

WORKDIR /app

# System dependencies needed by librosa / soundfile
# (kept BEFORE the ENV line below so this already-built layer stays cached)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Slow / unstable network: long timeouts, many retries, and resuming of
# interrupted downloads (resume needs pip >= 25.1, upgraded below; an older
# pip simply ignores PIP_RESUME_RETRIES).
ENV PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=10 \
    PIP_RESUME_RETRIES=10

# Copy requirements first (better for Docker cache)
COPY requirements.txt .

# The pip cache mount survives a failed build: wheels that finished
# downloading are not downloaded again on the next attempt.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy the source code
COPY src/ ./src/

# Mount points: datasets in, artifacts out (cardio_model.onnx is read from /artifacts)
RUN mkdir -p /data /artifacts

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src
ENV CARDIO_DATA_ROOT=/data
ENV CARDIO_ARTIFACTS_DIR=/artifacts

WORKDIR /app/src
EXPOSE 8001

# Serve the inference API. Training/benchmark scripts are run on demand:
#   docker compose exec audio-engine python train/benchmark.py
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]