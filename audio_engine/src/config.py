"""Central configuration for the audio engine.

Every path and every audio parameter lives here so that training,
inference and tests all use exactly the same values.

Supports three environments:
  - Docker (CARDIO_DATA_ROOT / CARDIO_ARTIFACTS_DIR from docker-compose)
  - Kaggle  (detected automatically via /kaggle)
  - Local   (falls back to <repo>/datasets and <repo>/artifacts)
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Environment detection
# --------------------------------------------------------------------------
ON_KAGGLE = Path("/kaggle").exists()

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
# This file is <repo>/audio_engine/src/config.py
AUDIO_ENGINE_ROOT = Path(__file__).resolve().parents[1]   # <repo>/audio_engine
PROJECT_ROOT = Path(__file__).resolve().parents[2]        # <repo>

if ON_KAGGLE:
    # On Kaggle the exported ourdataset is usually added as a dataset
    # or copied under /kaggle/working. Override with env var if needed.
    DATA_ROOT = Path(os.getenv("CARDIO_DATA_ROOT", "/kaggle/input/ourdataset"))
    ARTIFACTS_DIR = Path(os.getenv("CARDIO_ARTIFACTS_DIR", "/kaggle/working/artifacts"))
else:
    # Docker or local machine
    DATA_ROOT = Path(os.getenv("CARDIO_DATA_ROOT", PROJECT_ROOT / "datasets"))
    ARTIFACTS_DIR = Path(os.getenv("CARDIO_ARTIFACTS_DIR", AUDIO_ENGINE_ROOT / "artifacts"))

PHYSIONET_DIR = DATA_ROOT / "physionet"
PASCAL_DIR = DATA_ROOT / "pascal"
OURDATASET_DIR = Path(os.getenv("CARDIO_OURDATASET_DIR", DATA_ROOT / "ourdataset"))  # kfold{1,2,3}/train 66|test 34/{normal,abnormal}

MANIFEST_PATH = ARTIFACTS_DIR / "manifest.csv"
WINDOWS_PATH = ARTIFACTS_DIR / "windows.csv"

# --------------------------------------------------------------------------
# Datasets and labels
# --------------------------------------------------------------------------
PHYSIONET_SUBSETS = [
    "training-a", "training-b", "training-c",
    "training-d", "training-e", "training-f",
]
# REFERENCE.csv uses -1 = normal, 1 = abnormal.
PHYSIONET_LABELS = {-1: 0, 1: 1}

# PASCAL sub-folder -> label. "extra" (extrasystole) and "murmur" are both
# pathological, as in TP1.
PASCAL_FOLDERS = {"normal": 0, "extra": 1, "murmur": 1}

LABEL_NAMES = {0: "normal", 1: "abnormal"}
POSITIVE_CLASS = 1  # abnormal: the class whose Recall we maximize

# --------------------------------------------------------------------------
# Audio parameters (used from Step 3 onward)
# --------------------------------------------------------------------------
SAMPLE_RATE = 2000                     # Hz, required by the spec
WINDOW_SECONDS = 5                     # spec allows 2s or 5s
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS

N_FFT = 256                            # ~128 ms window at 2 kHz, FFT size for spectral analysis
HOP_LENGTH = 64                        # 32 ms -> ~157 frames per 5 s window, Distance between consecutive analysis frames
N_MELS = 64                            # Number of Mel bands for the Mel spectrogram
FMIN = 0.0
FMAX = SAMPLE_RATE / 2                 # Nyquist = 1000 Hz
N_MFCC = 20                            # Number of MFCCs to compute
TOP_DB = 80.0   # dynamic range kept in the Mel image

# --------------------------------------------------------------------------
# Preprocessing (Step 3)
# --------------------------------------------------------------------------
MIN_RECORDING_SECONDS = 1.0            # shorter recordings are unusable
EPS = 1e-8

# --------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------
N_FOLDS = 3                            # 3 folds -> 66% train / 34% test
SEED = 10                              # same seed as the prof's TP

# --------------------------------------------------------------------------
# MLflow
# --------------------------------------------------------------------------
if ON_KAGGLE:
    # Local file store on Kaggle (you can download the mlruns folder later)
    _default_mlflow = "file:///kaggle/working/mlruns"
else:
    _default_mlflow = "http://mlflow:5000"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", _default_mlflow)

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def relative_to_data_root(path: str | Path) -> str:
    """Store paths relative to DATA_ROOT so the manifest works on any machine."""
    return Path(path).relative_to(DATA_ROOT).as_posix()


def audio_path(relative: str) -> Path:
    """Inverse of relative_to_data_root: manifest entry -> absolute path."""
    return DATA_ROOT / relative