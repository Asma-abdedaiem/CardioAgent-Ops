"""Load the three representations from the exported kfold tree."""
from __future__ import annotations
 
from pathlib import Path
from typing import Tuple
 
import numpy as np
import soundfile as sf
 
import config
from features import load_data, load_png
 
 
def _stems(fold_idx: int, split: str, label_name: str) -> list[str]:
    folder = (
        config.OURDATASET_DIR
        / f"kfold{fold_idx + 1}"
        / split
        / label_name
    )
    if not folder.exists():
        return []
    return sorted(p.stem for p in folder.glob("*.data"))
 
 
def load_vectors(fold_idx: int, split: str) -> Tuple[np.ndarray, np.ndarray]:
    Xs, ys = [], []
    for label, name in enumerate(["normal", "abnormal"]):
        for stem in _stems(fold_idx, split, name):
            path = (
                config.OURDATASET_DIR
                / f"kfold{fold_idx + 1}" / split / name / f"{stem}.data"
            )
            Xs.append(load_data(path))
            ys.append(label)
    if not Xs:
        raise RuntimeError(f"No .data files for fold {fold_idx} / {split}")
    return np.stack(Xs).astype(np.float32), np.asarray(ys, dtype=np.int64)
 
 
def load_images(fold_idx: int, split: str) -> Tuple[np.ndarray, np.ndarray]:
    Xs, ys = [], []
    for label, name in enumerate(["normal", "abnormal"]):
        for stem in _stems(fold_idx, split, name):
            path = (
                config.OURDATASET_DIR
                / f"kfold{fold_idx + 1}" / split / name / f"{stem}.png"
            )
            img = load_png(path).astype(np.float32) / 255.0
            Xs.append(img)
            ys.append(label)
    X = np.stack(Xs)[:, None, :, :]          # (N, 1, H, W)
    return X, np.asarray(ys, dtype=np.int64)
 
 
def load_waveforms(fold_idx: int, split: str) -> Tuple[np.ndarray, np.ndarray]:
    Xs, ys = [], []
    for label, name in enumerate(["normal", "abnormal"]):
        folder = (
            config.OURDATASET_DIR
            / f"kfold{fold_idx + 1}" / split / name
        )
        for stem in _stems(fold_idx, split, name):
            y, _ = sf.read(folder / f"{stem}.wav", dtype="float32")
            Xs.append(y)
            ys.append(label)
    X = np.stack(Xs)[:, None, :]             # (N, 1, T)
    return X, np.asarray(ys, dtype=np.int64)
 
 
def load_recording_ids(fold_idx: int, split: str) -> np.ndarray:
    """Recording id of every window, in the SAME order as the three loaders above.
 
    A file is named "{recording_id}_w{window_idx:03d}", so the recording id is
    the stem without its "_w###" suffix. The loaders all walk normal then
    abnormal, each in sorted-stem order, and this function walks them the same
    way, so ids[i] is the recording of X[i] whatever the representation.
    """
    ids = []
    for name in ["normal", "abnormal"]:
        for stem in _stems(fold_idx, split, name):
            ids.append(stem.rsplit("_w", 1)[0])
    return np.asarray(ids)
 