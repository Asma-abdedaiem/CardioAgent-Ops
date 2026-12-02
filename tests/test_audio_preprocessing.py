
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "audio_engine" / "src")
)

import config
from preprocess import standardise, expected_windows, preprocess_signal
from features import feature_vector, mel_image


def test_recording_shorter_than_one_second_has_no_windows():
    signal = np.random.randn(1000).astype(np.float32)
    result = preprocess_signal(signal)

    assert result.shape == (0, config.WINDOW_SAMPLES)


def test_one_second_recording_is_tiled_to_one_window():
    signal = np.random.randn(config.SAMPLE_RATE).astype(np.float32)
    result = preprocess_signal(signal)

    assert result.shape == (1, config.WINDOW_SAMPLES)


def test_five_second_recording_produces_one_window():
    signal = np.random.randn(config.WINDOW_SAMPLES).astype(np.float32)
    result = preprocess_signal(signal)

    assert result.shape == (1, config.WINDOW_SAMPLES)


def test_ten_second_recording_produces_two_windows():
    signal = np.random.randn(2 * config.WINDOW_SAMPLES).astype(np.float32)
    result = preprocess_signal(signal)

    assert result.shape == (2, config.WINDOW_SAMPLES)


def test_incomplete_tail_is_dropped():
    signal = np.random.randn(
        2 * config.WINDOW_SAMPLES + 3000
    ).astype(np.float32)
    result = preprocess_signal(signal)

    assert result.shape == (2, config.WINDOW_SAMPLES)


def test_standardisation_produces_zero_mean_and_unit_std():
    signal = np.random.randn(1000).astype(np.float32)
    result = standardise(signal)

    assert np.isclose(result.mean(), 0, atol=1e-5)
    assert np.isclose(result.std(), 1, atol=1e-5)


def test_silent_signal_stays_zero():
    signal = np.zeros(config.WINDOW_SAMPLES, dtype=np.float32)
    result = standardise(signal)

    assert np.all(result == 0)


def test_expected_windows():
    assert expected_windows(0.5) == 0
    assert expected_windows(5.0) == 1
    assert expected_windows(10.0) == 2


def test_feature_vector_has_42_features():
    signal = np.random.randn(config.WINDOW_SAMPLES).astype(np.float32)
    result = feature_vector(signal)

    assert result.shape == (42,)
    assert result.dtype == np.float32
    assert np.all(np.isfinite(result))


def test_mel_image_has_expected_shape():
    signal = np.random.randn(config.WINDOW_SAMPLES).astype(np.float32)
    result = mel_image(signal)

    assert result.shape == (config.N_MELS, 157)
    assert result.dtype == np.uint8
