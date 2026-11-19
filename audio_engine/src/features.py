"""Step 5: one 5 s window -> the three representations the 5 models need.

    window  (10000 samples @ 2 kHz, already standardised by preprocess.py)
      |-- window itself      -> .wav   Transformer-CNN (raw waveform)
      |-- feature_vector()   -> .data  Decision Tree, SVM  (42 numbers)
      `-- mel_image()        -> .png   CNN, ResNet/VGG     (64 x 157 pixels)

These functions are the ONLY place where features are computed. They are used
by export_ourdataset.py (writes the kfold1/2/3 / train 66 / test 34 tree)
and later by the API (inference), so a model never sees features computed
differently at serving time.

Smoke test inside the container:   python features.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import librosa
import numpy as np
from PIL import Image

import config
import preprocess

# --------------------------------------------------------------------------
# 1D features (.data): MFCC + ZCR, summarised over time
# --------------------------------------------------------------------------
FEATURE_NAMES = (
    [f"mfcc{i}_mean" for i in range(config.N_MFCC)]
    + [f"mfcc{i}_std" for i in range(config.N_MFCC)]
    + ["zcr_mean", "zcr_std"]
)
N_FEATURES = len(FEATURE_NAMES)  # 20 + 20 + 2 = 42


def feature_vector(window: np.ndarray) -> np.ndarray:
    """Fixed-length summary of one window: mean and std over time of each
    MFCC coefficient and of the zero-crossing rate. Shape (42,), float32.

    The vector is NOT scaled here: scaling must be fitted on the training
    fold only, inside the model pipeline (see the SVM).
    """
    mfcc = librosa.feature.mfcc(
        y=window, sr=config.SAMPLE_RATE, n_mfcc=config.N_MFCC,
        n_fft=config.N_FFT, hop_length=config.HOP_LENGTH,
        n_mels=config.N_MELS, fmin=config.FMIN, fmax=config.FMAX,
    )
    zcr = librosa.feature.zero_crossing_rate(
        window, frame_length=config.N_FFT, hop_length=config.HOP_LENGTH
    )
    return np.concatenate(
        [mfcc.mean(axis=1), mfcc.std(axis=1), zcr.mean(axis=1), zcr.std(axis=1)]
    ).astype(np.float32)


# --------------------------------------------------------------------------
# 2D image (.png): Mel spectrogram
# --------------------------------------------------------------------------
def mel_db(window: np.ndarray) -> np.ndarray:
    """Mel spectrogram in dB, shape (N_MELS, frames) = (64, 157).

    ref=np.max puts the loudest cell at 0 dB and top_db clips everything
    below -TOP_DB, so values always lie in [-TOP_DB, 0].
    """
    S = librosa.feature.melspectrogram(
        y=window, sr=config.SAMPLE_RATE, n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH, n_mels=config.N_MELS,
        fmin=config.FMIN, fmax=config.FMAX,
    )
    return librosa.power_to_db(S, ref=np.max, top_db=config.TOP_DB).astype(np.float32)


def mel_image(window: np.ndarray) -> np.ndarray:
    """Mel spectrogram as an 8-bit grayscale image, shape (64, 157), uint8.

    Fixed linear mapping [-TOP_DB, 0] dB -> [0, 255]: the same dB always gives
    the same gray level, whatever the window. Low frequencies are at the
    bottom, like in a spectrogram plot. Pure pixels: no axes, no colorbar.
    """
    img = (mel_db(window) + config.TOP_DB) / config.TOP_DB * 255.0
    img = np.clip(img, 0, 255).round().astype(np.uint8)
    return np.ascontiguousarray(np.flipud(img))


# --------------------------------------------------------------------------
# File formats (defined once, used by the export and by the training scripts)
# --------------------------------------------------------------------------
def save_png(img: np.ndarray, path: Path) -> None:
    Image.fromarray(img).save(path)


def load_png(path: Path) -> np.ndarray:
    return np.array(Image.open(path))


def save_data(vec: np.ndarray, path: Path) -> None:
    """.data = a pickled float32 vector, like the .data files of the TPs."""
    with open(path, "wb") as f:
        pickle.dump(np.asarray(vec, dtype=np.float32), f)


def load_data(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------
# Loading the windows of one recording, with a safety net
# --------------------------------------------------------------------------
def load_windows_checked(path, n_expected: int | None = None) -> np.ndarray:
    """preprocess_file + a check against the count stored in windows.csv.

    windows.csv was built from header durations only; here we have the real
    audio, so we make sure both agree. A mismatch would silently misalign
    window_idx, so we fail loudly instead.
    """
    windows = preprocess.preprocess_file(path)
    if n_expected is not None and len(windows) != n_expected:
        raise ValueError(
            f"{path}: expected {n_expected} windows, got {len(windows)}"
        )
    return windows


# --------------------------------------------------------------------------
def main() -> None:
    import pandas as pd  # smoke test only

    win = pd.read_csv(config.WINDOWS_PATH)
    rec = win.drop_duplicates("recording_id").sort_values("n_windows").reset_index(drop=True)
    picks = rec.iloc[np.linspace(0, len(rec) - 1, 6).astype(int)]

    print(f"feature vector: {N_FEATURES} values | Mel image: "
          f"{config.N_MELS} x {1 + config.WINDOW_SAMPLES // config.HOP_LENGTH} pixels\n")

    all_vecs = []
    for r in picks.itertuples():
        w = load_windows_checked(config.audio_path(r.path), r.n_windows)
        vecs = np.stack([feature_vector(x) for x in w])
        img = mel_image(w[0])
        assert np.isfinite(vecs).all(), "NaN/inf in features"
        assert vecs.shape[1] == N_FEATURES
        assert img.shape == (config.N_MELS, 1 + config.WINDOW_SAMPLES // config.HOP_LENGTH)
        all_vecs.append(vecs)
        print(f"{r.recording_id[-30:]:30} windows={len(w):3d} vec={vecs.shape} "
              f"img={img.shape} {img.dtype} gray=[{img.min()},{img.max()}]")

    v = np.concatenate(all_vecs)
    print("\nScale of three features over these windows (min .. max):")
    for name in ("mfcc0_mean", "mfcc1_std", "zcr_mean"):
        col = v[:, FEATURE_NAMES.index(name)]
        print(f"  {name:12} {col.min():9.3f} .. {col.max():9.3f}")

    out_dir = config.ARTIFACTS_DIR / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("normal", "abnormal"):
        pool = rec[(rec.label_name == name) & (rec.n_windows >= 3)]
        r = pool.iloc[len(pool) // 2]
        w = load_windows_checked(config.audio_path(r.path), r.n_windows)
        save_png(mel_image(w[0]), out_dir / f"example_mel_{name}.png")
    print(f"\nExample images saved in {out_dir} (open them to eyeball the spectrograms)")


if __name__ == "__main__":
    main()