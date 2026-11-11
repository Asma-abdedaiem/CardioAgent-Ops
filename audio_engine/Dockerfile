# ================================
# Service 3: audio-engine
# ================================
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies needed by librosa / soundfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (better for Docker cache)
COPY requirements.txt .

# Install Python dependencies
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=100 --retries=10 -r requirements.txt

# Copy the source code
COPY src/ ./src/

# Create folder for artifacts (model will be saved here)
RUN mkdir -p /app/src/artifacts

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src

# Default command (you can change this later)
WORKDIR /app/src
CMD ["python", "train.py"]