"""Step 4: window table + leakage-free 3-fold split.

Turns manifest.csv (one row per recording) into windows.csv (one row per
5 s window) and decides, for every recording, in which fold it is the TEST set.

    python split.py        # builds artifacts/windows.csv and prints a report

Rules enforced here:
  * the split is made on groups (recordings), never on windows -> no leakage
  * folds are stratified on source x label (pascal/physionet x normal/abnormal)
  * every window carries rec_weight = 1 / n_windows, so a 122 s recording
    (24 windows) does not weigh 24 times more than a 5 s recording (1 window)

No audio is decoded here: window counts come from the durations in the
manifest, using the same rule as preprocess.py (expected_windows).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config
from preprocess import expected_windows


# --------------------------------------------------------------------------
# Building the table
# --------------------------------------------------------------------------
def group_of(rec: pd.DataFrame) -> pd.Series:
    """The unit that must never be split between train and test.

    Today: one recording = one group. If we ever find patient identifiers,
    this is the only function to change.
    """
    return rec["id"]


def assign_test_folds(rec: pd.DataFrame) -> np.ndarray:
    """For each recording, the fold (0..N_FOLDS-1) in which it is the test set.

    With 3 folds, a recording is test once and train twice -> 66% / 34%.
    """
    strata = rec["source"] + "_" + rec["label_name"]
    splitter = StratifiedGroupKFold(
        n_splits=config.N_FOLDS,
        shuffle=True, 
        random_state=config.SEED
    )
    fold = np.full(len(rec), -1, dtype=int)
    for k, (_, test_idx) in enumerate(splitter.split(rec, strata, groups=group_of(rec))):
        fold[test_idx] = k
    assert (fold >= 0).all(), "every recording must be in exactly one test fold"
    return fold


def build_windows(manifest: pd.DataFrame) -> pd.DataFrame:
    rec = manifest.copy()
    rec["n_windows"] = rec["duration_s"].apply(expected_windows)

    unusable = rec["n_windows"] == 0
    print(f"Recordings dropped before the split "
          f"(< {config.MIN_RECORDING_SECONDS}s): {int(unusable.sum())}")
    rec = rec[~unusable].reset_index(drop=True)

    rec["group"] = group_of(rec)
    rec["test_fold"] = assign_test_folds(rec)
    rec["rec_weight"] = 1.0 / rec["n_windows"]

    # One row per window: repeat each recording n_windows times, then number them.
    win = rec.loc[rec.index.repeat(rec["n_windows"])].reset_index(drop=True)
    win["window_idx"] = win.groupby("id").cumcount()
    win = win.rename(columns={"id": "recording_id"})

    cols = ["recording_id", "window_idx", "n_windows", "label", "label_name",
            "source", "subset", "test_fold", "rec_weight", "group", "path"]
    return win[cols]


# --------------------------------------------------------------------------
# Safety nets
# --------------------------------------------------------------------------
def check_no_leakage(win: pd.DataFrame) -> None:
    spread = win.groupby("group")["test_fold"].nunique()
    assert (spread == 1).all(), "a group appears in several folds: leakage!"
    assert not win.duplicated(["recording_id", "window_idx"]).any()

    for k in range(config.N_FOLDS):
        test, train = win[win.test_fold == k], win[win.test_fold != k]
        assert set(test["group"]).isdisjoint(train["group"]), f"fold {k}: overlap"
        assert test["label"].nunique() == 2, f"fold {k}: a class is missing in test"
        assert test["source"].nunique() == 2, f"fold {k}: a source is missing in test"
    print("Leakage check passed: no group shared between train and test.")


def report(win: pd.DataFrame) -> None:
    rec = win.drop_duplicates("recording_id")

    print("\n=== Test recordings per fold, by source x class ===")
    print(pd.crosstab(rec["test_fold"], [rec["source"], rec["label_name"]]))

    g = win.groupby("test_fold")
    summary = pd.DataFrame({
        "recordings": rec.groupby("test_fold").size(),
        "windows": g.size(),
        "windows_%": (100 * g.size() / len(win)).round(1),
        "abnormal_windows_%": (100 * g["label"].mean()).round(1),
    })
    print("\n=== Test set size per fold ===")
    print(summary)

    print("\n=== Windows per recording (min / median / max) by source ===")
    print(rec.groupby("source")["n_windows"].agg(["min", "median", "max"]))


# --------------------------------------------------------------------------
# API used by the training scripts
# --------------------------------------------------------------------------
def load_windows() -> pd.DataFrame:
    return pd.read_csv(config.WINDOWS_PATH)


def get_fold(win: pd.DataFrame, k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test) for fold k."""
    is_test = win["test_fold"] == k
    return win[~is_test].reset_index(drop=True), win[is_test].reset_index(drop=True)


def training_weights(train: pd.DataFrame) -> np.ndarray:
    """Per-window weights = recording weight x class-balancing factor.

    * rec_weight (1 / n_windows): every recording counts the same.
    * class factor: after that, normal and abnormal carry the same total weight.
    * normalised to mean 1, so SVM's C and learning rates keep their usual scale.

    Use this INSTEAD of class_weight="balanced" (using both would count the
    imbalance twice). Compute it on the TRAIN part only.
    """
    w = train["rec_weight"].to_numpy(dtype=float)
    y = train["label"].to_numpy()
    out = np.empty_like(w)
    for c in (0, 1):
        m = y == c
        out[m] = w[m] / (2 * w[m].sum())
    return out * (len(out) / out.sum())


# --------------------------------------------------------------------------
def main() -> None:
    manifest = pd.read_csv(config.MANIFEST_PATH)
    win = build_windows(manifest)
    check_no_leakage(win)

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    win.to_csv(config.WINDOWS_PATH, index=False)
    report(win)
    print(f"\nWindow table written: {config.WINDOWS_PATH} "
          f"({len(win)} windows, {win['recording_id'].nunique()} recordings)")


if __name__ == "__main__":
    main()