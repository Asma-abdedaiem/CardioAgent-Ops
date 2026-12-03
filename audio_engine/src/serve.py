"""Step 8a: raw WAV -> per-window probabilities -> ONE decision per recording.
 
Inference pipeline (it must mirror training exactly):
 
    WAV (path or file-like)
      -> preprocess.preprocess_file   load @ 2 kHz, 5 s windows, standardise
      -> features.mel_image           uint8 64x157 image (same function that
                                      wrote the .png files used for training)
      -> / 255.0, shape (N, 1, 64, 157)   (same as data/loaders.load_images)
      -> ONNX Runtime                 logits (N, 2)
      -> softmax                      P(abnormal) per window
      -> aggregate                    one score + one label per recording
 
Smoke test (inside the container, from audio_engine/src):
    PYTHONPATH=. python serve.py
"""
from __future__ import annotations
 
import os
import time
from pathlib import Path
 
import numpy as np
import onnxruntime as ort
 
import config
import preprocess
from features import mel_image
 
MODEL_PATH = Path(os.getenv("CARDIO_MODEL_PATH", config.ARTIFACTS_DIR / "cardio_model.onnx"))
 
# PROVISIONAL: the aggregation rule is a project decision still to be made
# (compare the rules on out-of-fold predictions). "mean" is only a placeholder.
AGGREGATION = "mean"
THRESHOLD = 0.55  # decision: abnormal if score >= THRESHOLD
 
 
# --------------------------------------------------------------------------
# Pure functions (easy to unit-test)
# --------------------------------------------------------------------------
def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax, numerically stable (subtract the row max first)."""
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
 
 
def windows_to_batch(windows: np.ndarray) -> np.ndarray:
    """(n, 10000) standardised windows -> (n, 1, 64, 157) float32 in [0, 1].
 
    Identical to what training saw: mel_image() gives the uint8 image saved as
    .png, and data/loaders.load_images divides it by 255.
    """
    imgs = np.stack([mel_image(w) for w in windows]).astype(np.float32) / 255.0
    return imgs[:, None, :, :]
 
 
def aggregate(p_abnormal: np.ndarray, rule: str = AGGREGATION,
              threshold: float = THRESHOLD) -> float:
    """Collapse the window probabilities of one recording into one score in [0, 1].
 
    mean : average probability                 (conservative)
    max  : the most suspicious window          (favours recall, more false alarms)
    vote : fraction of windows with p >= threshold (majority-vote style)
    The recording is flagged abnormal when score >= threshold.
    """
    if rule == "mean":
        return float(p_abnormal.mean())
    if rule == "max":
        return float(p_abnormal.max())
    if rule == "vote":
        return float((p_abnormal >= threshold).mean())
    raise ValueError(f"unknown aggregation rule: {rule!r}")
 
 
# --------------------------------------------------------------------------
# Predictor
# --------------------------------------------------------------------------
class CardioPredictor:
    """Loads the ONNX model once; call predict() for every recording."""
 
    def __init__(self, model_path: Path = MODEL_PATH):
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name  # "mel"
 
    def predict_windows(self, windows: np.ndarray) -> np.ndarray:
        """P(abnormal) for each window, shape (n,)."""
        logits = self.session.run(None, {self.input_name: windows_to_batch(windows)})[0]
        return softmax(logits)[:, config.POSITIVE_CLASS]
 
    def predict(self, source, rule: str = AGGREGATION,
                threshold: float = THRESHOLD) -> dict:
        """source: a path or a file-like object (e.g. the uploaded .wav bytes)."""
        t0 = time.perf_counter()
        windows = preprocess.preprocess_file(source)
        if len(windows) == 0:
            raise ValueError(
                f"recording too short (< {config.MIN_RECORDING_SECONDS} s): no usable window")
 
        p = self.predict_windows(windows)
        score = aggregate(p, rule, threshold)
        label = config.POSITIVE_CLASS if score >= threshold else 1 - config.POSITIVE_CLASS
        return {
            "label": config.LABEL_NAMES[label],
            "score": round(score, 4),
            "rule": rule,
            "threshold": threshold,
            "n_windows": int(len(windows)),
            "window_probs": [round(float(x), 4) for x in p],
            "latency_ms": round(1000 * (time.perf_counter() - t0), 1),
        }
 
 
# --------------------------------------------------------------------------
# Smoke test
# --------------------------------------------------------------------------
def parity_check(predictor: CardioPredictor) -> None:
    """Serving input must equal the training input (no training/serving skew).
 
    Takes one recording, builds its model input with the inference path, and
    compares it with the .png files exported for training.
    """
    import pandas as pd
 
    from features import load_png
 
    win = pd.read_csv(config.WINDOWS_PATH)
    rec = win.drop_duplicates("recording_id").sample(1, random_state=config.SEED).iloc[0]
    split = "test 34" if int(rec.test_fold) == 0 else "train 66"
    folder = config.OURDATASET_DIR / "kfold1" / split / rec.label_name
 
    served = windows_to_batch(preprocess.preprocess_file(config.audio_path(rec.path)))
    trained = np.stack([
        load_png(folder / f"{rec.recording_id}_w{i:03d}.png").astype(np.float32) / 255.0
        for i in range(int(rec.n_windows))
    ])[:, None, :, :]
 
    assert served.shape == trained.shape, f"shape mismatch {served.shape} vs {trained.shape}"
    diff = float(np.abs(served - trained).max())
    print(f"[parity] {rec.recording_id[-30:]}: {served.shape[0]} windows, "
          f"max |served - trained| = {diff:.6f}")
    assert diff <= 1 / 255 + 1e-6, "serving input differs from training input!"
 
 
def main() -> None:
    import pandas as pd
 
    print(f"model: {MODEL_PATH}")
    predictor = CardioPredictor()
    parity_check(predictor)
 
    man = pd.read_csv(config.MANIFEST_PATH)
    picks = pd.concat([
        man[man.label_name == name].sample(3, random_state=config.SEED)
        for name in ("normal", "abnormal")
    ])
    print("\ntrue label -> prediction (these recordings were used to train the "
          "exported model, so this only proves the pipeline runs, not its accuracy)")
    for r in picks.itertuples():
        out = predictor.predict(config.audio_path(r.path))
        print(f"  {r.label_name:8s} -> {out['label']:8s} score={out['score']:.3f} "
              f"windows={out['n_windows']:3d} {out['latency_ms']:6.1f} ms")
 
 
if __name__ == "__main__":
    main()
 