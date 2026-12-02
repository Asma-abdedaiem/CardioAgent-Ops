import io
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "audio_engine" / "src")
)

import config
import preprocess
from serve import (
    CardioPredictor,
    aggregate,
    softmax,
    windows_to_batch,
)


MODEL_PATH = Path("/artifacts/cardio_model.onnx")


@pytest.fixture(scope="module")
def predictor():
    assert MODEL_PATH.exists(), f"ONNX model not found: {MODEL_PATH}"
    return CardioPredictor(MODEL_PATH)


def make_test_wav(duration=5.0):
    """Generate a synthetic WAV recording in memory."""
    sample_rate = config.SAMPLE_RATE
    t = np.arange(int(duration * sample_rate)) / sample_rate

    rng = np.random.default_rng(42)
    signal = (
        0.5 * np.sin(2 * np.pi * 440 * t)
        + 0.05 * rng.normal(size=len(t))
    )

    buffer = io.BytesIO()
    sf.write(buffer, signal.astype(np.float32), sample_rate, format="WAV")
    buffer.seek(0)
    return buffer


def test_softmax_returns_valid_probabilities():
    logits = np.array([[2.0, 4.0], [5.0, 1.0]], dtype=np.float32)

    probabilities = softmax(logits)

    assert probabilities.shape == (2, 2)
    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_softmax_handles_large_logits():
    logits = np.array([[1000.0, 1001.0]], dtype=np.float32)

    probabilities = softmax(logits)

    assert np.all(np.isfinite(probabilities))
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_aggregation_mean():
    probabilities = np.array([0.2, 0.6, 0.4])

    assert aggregate(probabilities, "mean") == pytest.approx(0.4)


def test_aggregation_max():
    probabilities = np.array([0.2, 0.6, 0.4])

    assert aggregate(probabilities, "max") == pytest.approx(0.6)


def test_aggregation_vote():
    probabilities = np.array([0.2, 0.7, 0.8])

    assert aggregate(probabilities, "vote", threshold=0.5) == pytest.approx(2 / 3)


def test_aggregation_rejects_unknown_rule():
    with pytest.raises(ValueError, match="unknown aggregation rule"):
        aggregate(np.array([0.2, 0.8]), "invalid")


def test_windows_to_batch_has_expected_shape():
    windows = np.random.default_rng(42).normal(
        size=(2, config.WINDOW_SAMPLES)
    ).astype(np.float32)

    batch = windows_to_batch(windows)

    assert batch.shape == (2, 1, config.N_MELS, 157)
    assert batch.dtype == np.float32
    assert np.all(np.isfinite(batch))
    assert batch.min() >= 0
    assert batch.max() <= 1


def test_onnx_model_loads_and_exposes_input(predictor):
    inputs = predictor.session.get_inputs()
    outputs = predictor.session.get_outputs()

    assert len(inputs) >= 1
    assert len(outputs) >= 1
    assert predictor.input_name == inputs[0].name


def test_real_onnx_inference_returns_probabilities(predictor):
    windows = preprocess.preprocess_signal(
        np.random.default_rng(42).normal(
            size=config.WINDOW_SAMPLES
        ).astype(np.float32)
    )

    probabilities = predictor.predict_windows(windows)

    assert probabilities.shape == (1,)
    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_end_to_end_prediction_from_wav(predictor):
    result = predictor.predict(make_test_wav())

    assert result["label"] in config.LABEL_NAMES.values()
    assert 0 <= result["score"] <= 1
    assert result["rule"] == "mean"
    assert result["threshold"] == 0.5
    assert result["n_windows"] == 1
    assert len(result["window_probs"]) == 1
    assert 0 <= result["window_probs"][0] <= 1
    assert result["latency_ms"] >= 0


def test_end_to_end_rejects_recording_shorter_than_one_second(predictor):
    with pytest.raises(ValueError, match="recording too short"):
        predictor.predict(make_test_wav(duration=0.5))
