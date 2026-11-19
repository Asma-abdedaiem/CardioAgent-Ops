"""Step 6: materialize the three representations under the professor's required layout.

Final structure (deliberate duplication across folds):

    ourdataset/
      kfold1/
        train 66/
          normal/   {recording_id}_w{idx:03d}.{wav,data,png}
          abnormal/
        test 34/
          normal/
          abnormal/
      kfold2/
        ...
      kfold3/
        ...

For fold k a recording is placed in "test 34" when its test_fold == k,
otherwise it goes into "train 66". Because the split is recording-level,
every window of a recording lands in the same train/test folder.

"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

import config
from features import (
    feature_vector,
    load_windows_checked,
    mel_image,
    save_data,
    save_png,
)


# --------------------------------------------------------------------------
# Naming helpers
# --------------------------------------------------------------------------
def fold_dir_name(fold_idx: int) -> str:
    """0 -> kfold1, 1 -> kfold2, 2 -> kfold3"""
    return f"kfold{fold_idx + 1}"


def split_dir_name(is_test: bool) -> str:
    return "test 34" if is_test else "train 66"


def stem(recording_id: str, window_idx: int) -> str:
    return f"{recording_id}_w{window_idx:03d}"


def target_folder(out_root: Path, fold_idx: int, is_test: bool, label_name: str) -> Path:
    return (
        out_root
        / fold_dir_name(fold_idx)
        / split_dir_name(is_test)
        / label_name
    )


# --------------------------------------------------------------------------
# Core write logic
# --------------------------------------------------------------------------
def write_window(
    folder: Path,
    recording_id: str,
    window_idx: int,
    window: np.ndarray,
) -> bool:
    """Write the three representations of one window. Returns True if files were created."""
    s = stem(recording_id, window_idx)
    wav_path = folder / f"{s}.wav"
    data_path = folder / f"{s}.data"
    png_path = folder / f"{s}.png"

    # skip only if the complete triplet already exists
    if wav_path.exists() and data_path.exists() and png_path.exists():
        return False

    folder.mkdir(parents=True, exist_ok=True)

    # 1. standardized waveform (float32) – exactly what the Transformer sees
    sf.write(wav_path, window, config.SAMPLE_RATE, subtype="FLOAT")

    # 2. 42-dim vector for DT / SVM
    save_data(feature_vector(window), data_path)

    # 3. Mel image for the CNNs
    save_png(mel_image(window), png_path)
    return True


def export_recording(
    rec_id: str,
    path: Path,
    n_windows: int,
    label_name: str,
    test_fold: int,
    out_root: Path,
) -> int:
    """
    Load the recording once, then write every window into the three folds
    (train or test according to test_fold).
    Returns the number of window-triplets that were actually written.
    """
    windows = load_windows_checked(path, n_expected=n_windows)
    written = 0

    for fold_idx in range(config.N_FOLDS):
        is_test = fold_idx == test_fold
        folder = target_folder(out_root, fold_idx, is_test, label_name)

        for idx, w in enumerate(windows):
            if write_window(folder, rec_id, idx, w):
                written += 1

    return written


# --------------------------------------------------------------------------
def main() -> None:
    win = pd.read_csv(config.WINDOWS_PATH)
    # one row per recording is enough (all windows share the same test_fold)
    rec = (
        win.drop_duplicates("recording_id")
        .sort_values("recording_id")
        .reset_index(drop=True)
    )

    out_root = config.OURDATASET_DIR
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Exporting {len(rec)} recordings × {config.N_FOLDS} folds")
    print(f"Target root: {out_root}\n")

    total_written = 0
    for i, r in enumerate(rec.itertuples(), start=1):
        n = export_recording(
            rec_id=r.recording_id,
            path=config.audio_path(r.path),
            n_windows=int(r.n_windows),
            label_name=r.label_name,
            test_fold=int(r.test_fold),
            out_root=out_root,
        )
        total_written += n
        if i % 50 == 0 or i == len(rec):
            print(f"  [{i}/{len(rec)}] written so far: {total_written} triplets")

    # ------------------------------------------------------------------
    # Inventory
    # ------------------------------------------------------------------
    print("\n=== Inventory per fold ===")
    for fold_idx in range(config.N_FOLDS):
        kname = fold_dir_name(fold_idx)
        for split in ("train 66", "test 34"):
            for cls in ("normal", "abnormal"):
                folder = out_root / kname / split / cls
                n_wav = len(list(folder.glob("*.wav"))) if folder.exists() else 0
                print(f"  {kname}/{split}/{cls}: {n_wav:5d} windows")

    n_wav = sum(1 for _ in out_root.rglob("*.wav"))
    n_data = sum(1 for _ in out_root.rglob("*.data"))
    n_png = sum(1 for _ in out_root.rglob("*.png"))
    print(f"\nTotal files on disk: {n_wav} .wav / {n_data} .data / {n_png} .png")
    print(f"(expected ≈ {len(win) * config.N_FOLDS} windows because of the 3-fold copy)")
    print(f"Newly written triplets this run: {total_written}")
    print(f"Location: {out_root}")


if __name__ == "__main__":
    main()