"""Step 1: merge PASCAL + PhysioNet into a single manifest.csv.

Unlike TP1, this script does NOT copy any audio. It only records where each
recording lives, its label and some metadata.

Run inside the container:   python prepare.py
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pandas as pd
import soundfile as sf

import config


def _md5(path: Path) -> str:
    """Content hash, used to detect identical files (duplicates)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _record(path: Path, label: int, source: str, subset: str) -> dict | None:
    """Build one manifest row, or None if the file cannot be read."""
    try:
        info = sf.info(str(path))  # reads the header only, no decoding
    except (RuntimeError, OSError) as exc:
        print(f"[WARN] unreadable audio, skipped: {path} ({exc})")
        return None
    return {
        "id": f"{source}_{subset}_{path.stem}",
        "path": config.relative_to_data_root(path),
        "label": label,
        "label_name": config.LABEL_NAMES[label],
        "source": source,
        "subset": subset,
        "orig_sr": info.samplerate,
        "duration_s": round(info.duration, 3),
        "md5": _md5(path),
    }


def collect_physionet() -> list[dict]:
    rows: list[dict] = []
    for subset in config.PHYSIONET_SUBSETS:
        folder = config.PHYSIONET_DIR / subset
        reference = folder / "REFERENCE.csv"
        if not reference.exists():
            print(f"[WARN] missing {reference}, subset skipped")
            continue

        with open(reference, newline="") as f:
            for row in csv.reader(f):
                if len(row) < 2:
                    continue
                name, raw_label = row[0].strip(), row[1].strip()
                try:
                    label = config.PHYSIONET_LABELS[int(raw_label)]
                except (ValueError, KeyError):
                    print(f"[WARN] unexpected label '{raw_label}' for {name}, skipped")
                    continue

                wav = folder / f"{name}.wav"
                if not wav.exists():
                    print(f"[WARN] listed but missing: {wav}")
                    continue

                rec = _record(wav, label, "physionet", subset)
                if rec:
                    rows.append(rec)
    return rows


def collect_pascal() -> list[dict]:
    rows: list[dict] = []
    for folder_name, label in config.PASCAL_FOLDERS.items():
        folder = config.PASCAL_DIR / folder_name
        if not folder.is_dir():
            print(f"[WARN] missing folder {folder}, skipped")
            continue
        for wav in sorted(folder.glob("*.wav")):
            rec = _record(wav, label, "pascal", folder_name)
            if rec:
                rows.append(rec)
    return rows


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop byte-identical files; drop all copies if they disagree on label."""
    conflicting = df.groupby("md5")["label"].transform("nunique") > 1
    if conflicting.any():
        print(f"[WARN] {int(conflicting.sum())} files share content but have "
              f"different labels: removed")
        df = df[~conflicting]

    before = len(df)
    df = df.drop_duplicates(subset="md5", keep="first")
    print(f"Duplicates removed: {before - len(df)}")
    return df


def build_manifest() -> pd.DataFrame:
    rows = collect_physionet() + collect_pascal()
    if not rows:
        raise RuntimeError(
            f"No audio found. Check DATA_ROOT = {config.DATA_ROOT} "
            "(or set CARDIO_DATA_ROOT)."
        )

    df = pd.DataFrame(rows)
    df = remove_duplicates(df)
    assert df["id"].is_unique, "recording ids must be unique"
    return df.sort_values("id").reset_index(drop=True)


def print_summary(df: pd.DataFrame) -> None:
    print("\n=== Recordings per source and class ===")
    print(df.groupby(["source", "label_name"]).size().unstack(fill_value=0))
    print("\n=== Class balance ===")
    print(df["label_name"].value_counts())
    print("\n=== Duration (s) per class ===")
    print(df.groupby("label_name")["duration_s"].describe().round(2))
    print(f"\nOriginal sample rates found: {sorted(int(s) for s in df['orig_sr'].unique())}")


def main() -> None:
    df = build_manifest()
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.MANIFEST_PATH, index=False)
    print_summary(df)
    print(f"\nManifest written: {config.MANIFEST_PATH} ({len(df)} recordings)")


if __name__ == "__main__":
    main()