"""Step 3: raw recording -> fixed-length, normalised windows.

Pipeline (identical for training and for the API at inference time):

    load @ 2000 Hz (mono)  ->  cut into 5 s windows  ->  per-window
    standardisation (mean 0, std 1)

Smoke test inside the container:   python preprocess.py
"""
from __future__ import annotations

import numpy as np
import librosa

import config

W = config.WINDOW_SAMPLES
MIN_REC_SAMPLES = int(config.MIN_RECORDING_SECONDS * config.SAMPLE_RATE)


def load_audio(source) -> np.ndarray:
    """Load a path or a file-like object, mono, resampled to config.SAMPLE_RATE.

    librosa applies an anti-aliasing resampler, so 44.1 kHz and 4 kHz
    recordings can be brought to 2 kHz safely.
    """
    y, _ = librosa.load(source, sr=config.SAMPLE_RATE, mono=True)
    return y.astype(np.float32)


def standardise(x: np.ndarray) -> np.ndarray:
    """Remove DC offset and scale to unit variance (silent window -> zeros)."""
    x = x - x.mean()
    std = x.std()
    return (x / std).astype(np.float32) if std > config.EPS else np.zeros_like(x)


def _n_windows(n_samples: int) -> int:
    """Single source of truth for the windowing rule.

    - shorter than MIN_RECORDING_SECONDS -> unusable: 0 windows
    - shorter than one window            -> 1 window (the recording is tiled)
    - otherwise                          -> only full windows; the leftover
                                            tail (less than one window) is dropped
    """
    if n_samples < MIN_REC_SAMPLES:
        return 0
    return max(1, n_samples // W)


def expected_windows(duration_s: float) -> int:
    """Number of windows from the duration alone (no audio decoding)."""
    return _n_windows(int(round(duration_s * config.SAMPLE_RATE)))


def _fit_to_window(segment: np.ndarray) -> np.ndarray:
    """Tile a short recording up to one window.

    Zero-padding would add artificial silence that correlates with recording
    length (and therefore with the source dataset). Heart sounds are
    quasi-periodic, so repeating the segment looks natural to the model.
    """
    reps = int(np.ceil(W / len(segment)))
    return np.tile(segment, reps)[:W]


def preprocess_signal(y: np.ndarray) -> np.ndarray:
    """Already-loaded 2 kHz signal -> array of shape (n_windows, WINDOW_SAMPLES)."""
    n = _n_windows(len(y))
    if n == 0:
        return np.empty((0, W), dtype=np.float32)

    if len(y) < W:
        windows = [_fit_to_window(y)]
    else:
        windows = [y[i * W:(i + 1) * W] for i in range(n)]
    return np.stack([standardise(w) for w in windows])


def preprocess_file(source) -> np.ndarray:
    return preprocess_signal(load_audio(source))


def main() -> None:
    import pandas as pd  # only needed for this smoke test, not at inference

    df = pd.read_csv(config.MANIFEST_PATH)
    df["n_windows"] = df["duration_s"].apply(expected_windows)

    print("=== Estimated windows (from durations only) ===")
    per_class = df.groupby("label_name")["n_windows"].sum()
    print(per_class.to_string())
    print(f"abnormal share of windows: {100 * per_class['abnormal'] / per_class.sum():.1f}%")
    print(f"recordings dropped (< {config.MIN_RECORDING_SECONDS}s): {(df.n_windows == 0).sum()}")

    usable = df[df.n_windows > 0].sort_values("duration_s").reset_index(drop=True)
    picks = usable.iloc[np.linspace(0, len(usable) - 1, 6).astype(int)]

    print("\n=== Real preprocessing on 6 recordings (short -> long) ===")
    for r in picks.itertuples():
        w = preprocess_file(config.audio_path(r.path))
        print(f"{r.id[-32:]:32} src_sr={r.orig_sr:5d} dur={r.duration_s:7.2f}s "
              f"expected={r.n_windows:3d} got={len(w):3d} shape={w.shape} "
              f"mean={w.mean():+.3f} std={w.std():.3f}")


if __name__ == "__main__":
    main()