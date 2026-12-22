import io
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "audio_engine" / "src")
)

import app as audio_app
import config
from serve import AGGREGATION

def make_wav(duration=5.0):
    sr = config.SAMPLE_RATE
    t = np.arange(int(duration * sr)) / sr
    signal = (
        0.5 * np.sin(2 * np.pi * 440 * t)
        + 0.05 * np.random.default_rng(42).normal(size=len(t))
    )

    buffer = io.BytesIO()
    sf.write(buffer, signal.astype(np.float32), sr, format="WAV")
    return buffer.getvalue()


@patch("app.tracking.log_inference")
def test_health_endpoint(mock_tracking):
    with TestClient(audio_app.app) as client:
        response = client.get("/health")

    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "audio-engine"
    assert data["model_version"]


@patch("app.tracking.log_inference")
def test_predict_valid_wav(mock_tracking):
    wav = make_wav()

    with TestClient(audio_app.app) as client:
        response = client.post(
            "/predict",
            files={"file": ("test.wav", wav, "audio/wav")}
        )

    assert response.status_code == 200

    data = response.json()
    assert data["label"] in {"normal", "abnormal"}
    assert 0 <= data["confidence"] <= 1
    assert 0 <= data["p_abnormal"] <= 1
    assert data["n_segments"] == 1
    assert data["model_version"]
    assert data["rule"] == AGGREGATION
    assert isinstance(data["window_probs"], list)
    assert data["latency_ms"] >= 0


@patch("app.tracking.log_inference")
def test_predict_empty_file(mock_tracking):
    with TestClient(audio_app.app) as client:
        response = client.post(
            "/predict",
            files={"file": ("empty.wav", b"", "audio/wav")}
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "empty file"


@patch("app.tracking.log_inference")
def test_predict_too_short_audio(mock_tracking):
    wav = make_wav(duration=0.5)

    with TestClient(audio_app.app) as client:
        response = client.post(
            "/predict",
            files={"file": ("short.wav", wav, "audio/wav")}
        )

    assert response.status_code == 422


@patch("app.tracking.log_inference")
def test_predict_invalid_audio(mock_tracking):
    with TestClient(audio_app.app) as client:
        response = client.post(
            "/predict",
            files={"file": ("invalid.wav", b"not a wav file", "audio/wav")}
        )

    assert response.status_code == 422
