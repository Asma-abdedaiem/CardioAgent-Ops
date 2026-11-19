# ================================
# Service 3: audio-engine
# Build context: ./audio_engine  (see docker-compose.yml)
# ================================
FROM python:3.10-slim

WORKDIR /app

# System dependencies needed by librosa / soundfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (better for Docker cache)
COPY requirements.txt .

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=100 --retries=10 -r requirements.txt

# Copy the source code
COPY src/ ./src/

# Mount points: datasets in, artifacts out
RUN mkdir -p /data /artifacts

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src
ENV CARDIO_DATA_ROOT=/data
ENV CARDIO_ARTIFACTS_DIR=/artifacts

WORKDIR /app/src
CMD ["python", "train.py"]