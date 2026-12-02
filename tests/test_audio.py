import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "audio_engine" / "src")
)

import config
import preprocess
import features


def test_short_recording_is_rejected():
    samples = np.zeros(
        int(config.MIN_RECORDING_SECONDS * config.SAMPLE_RATE) - 1,
        dtype=np.float32
    )

    windows = preprocess.preprocess_signal(samples)

    assert windows.shape == (0, config.WINDOW_SAMPLES)


def test_recording_shorter_than_window_is_tiled():
    samples = np.random.default_rng(10).normal(
        size=config.SAMPLE_RATE * 2
    ).astype(np.float32)

    windows = preprocess.preprocess_signal(samples)

    assert windows.shape == (1, config.WINDOW_SAMPLES)


def test_exact_five_seconds_produces_one_window():
    samples = np.random.default_rng(10).normal(
        size=config.WINDOW_SAMPLES
    ).astype(np.float32)

    windows = preprocess.preprocess_signal(samples)

    assert windows.shape == (1, config.WINDOW_SAMPLES)


def test_incomplete_tail_is_dropped():
    samples = np.random.default_rng(10).normal(
        size=config.WINDOW_SAMPLES * 2 + 500
    ).astype(np.float32)

    windows = preprocess.preprocess_signal(samples)

    assert windows.shape == (2, config.WINDOW_SAMPLES)


def test_standardise_produces_zero_mean_unit_std():
    samples = np.random.default_rng(10).normal(
        size=config.WINDOW_SAMPLES
    ).astype(np.float32)

    result = preprocess.standardise(samples)

    assert result.dtype == np.float32
    assert np.isclose(result.mean(), 0, atol=1e-5)
    assert np.isclose(result.std(), 1, atol=1e-5)


def test_standardise_silent_window_returns_zeros():
    samples = np.zeros(config.WINDOW_SAMPLES, dtype=np.float32)

    result = preprocess.standardise(samples)

    assert np.all(result == 0)


def test_feature_vector_has_expected_shape():
    samples = np.random.default_rng(10).normal(
        size=config.WINDOW_SAMPLES
    ).astype(np.float32)

    result = features.feature_vector(samples)

    assert result.shape == (features.N_FEATURES,)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()


def test_mel_image_has_expected_shape_and_type():
    samples = np.random.default_rng(10).normal(
        size=config.WINDOW_SAMPLES
    ).astype(np.float32)

    result = features.mel_image(samples)

    expected_frames = 1 + config.WINDOW_SAMPLES // config.HOP_LENGTH

    assert result.shape == (config.N_MELS, expected_frames)
    assert result.dtype == np.uint8
    assert result.min() >= 0
    assert result.max() <= 255

from serve import softmax, aggregate


def test_softmax_probabilities_sum_to_one():
    logits = np.array([[2.0, 1.0], [0.5, 3.0]])

    probabilities = softmax(logits)

    assert probabilities.shape == (2, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_softmax_is_numerically_stable():
    logits = np.array([[1000.0, 1001.0]])

    probabilities = softmax(logits)

    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_mean_aggregation():
    probabilities = np.array([0.2, 0.6, 0.8])

    assert aggregate(probabilities, rule="mean") == pytest.approx(0.5333, abs=1e-3)


def test_max_aggregation():
    probabilities = np.array([0.2, 0.6, 0.8])

    assert aggregate(probabilities, rule="max") == pytest.approx(0.8)


def test_vote_aggregation():
    probabilities = np.array([0.2, 0.6, 0.8])

    assert aggregate(probabilities, rule="vote", threshold=0.5) == pytest.approx(2 / 3)


def test_unknown_aggregation_rule_rejected():
    with pytest.raises(ValueError):
        aggregate(np.array([0.2, 0.8]), rule="invalid")