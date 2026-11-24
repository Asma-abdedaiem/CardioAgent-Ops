"""Train the winning model on ALL windows, export it to ONNX, register it in MLflow.

Run from audio_engine/src:
    PYTHONPATH=. python train/export_onnx.py
"""
from __future__ import annotations

import json
import random

import mlflow
import mlflow.onnx
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config
from data.loaders import load_images
from models.custom_cnn import CustomCNN

EPOCHS = 12  # same as train_custom_cnn in the benchmark
REGISTERED_NAME = "cardio-model"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_benchmark() -> dict:
    """The winner comes from the benchmark, not from memory."""
    path = config.ARTIFACTS_DIR / "benchmark_summary.json"
    summary = json.loads(path.read_text())
    best = summary["best_model"]
    if best != "CustomCNN":
        raise SystemExit(
            f"Benchmark winner is {best}, but this script only builds CustomCNN. "
            "Update the script before exporting."
        )
    return summary["models"][best]


def train_final(X: np.ndarray, y: np.ndarray) -> CustomCNN:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CustomCNN().to(device)

    counts = np.bincount(y, minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2.0 * counts), device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
        batch_size=32, shuffle=True,
    )

    model.train()
    for epoch in range(EPOCHS):
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        print(f"  epoch {epoch + 1}/{EPOCHS}  loss={total / len(X):.4f}")
    return model.cpu().eval()


def export(model: nn.Module, path, h: int, w: int) -> None:
    dummy = torch.randn(1, 1, h, w)
    kwargs = dict(
        input_names=["mel"], output_names=["logits"],
        dynamic_axes={"mel": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
    except Exception as exc:  # noqa: BLE001
        print(f"Legacy exporter failed ({type(exc).__name__}), trying dynamo exporter")
        torch.onnx.export(model, dummy, str(path), dynamo=True, **kwargs)


def main() -> None:
    bench = read_benchmark()
    set_seed(config.SEED)

    # Every fold folder holds all windows (train + test), so train 66 +
    # test 34 of fold 1 = the full dataset.
    Xa, ya = load_images(0, "train 66")
    Xb, yb = load_images(0, "test 34")
    X = np.concatenate([Xa, Xb])
    y = np.concatenate([ya, yb])
    print(f"Training on {len(X)} windows, image shape {X.shape[1:]}")

    model = train_final(X, y)

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.ARTIFACTS_DIR / "cardio_model.onnx"
    export(model, out, X.shape[2], X.shape[3])
    print(f"Saved {out}")

    # Check: ONNX Runtime must match PyTorch on real windows
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    sample = X[:200]
    onnx_logits = sess.run(None, {"mel": sample})[0]
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(sample)).numpy()
    agree = float((onnx_logits.argmax(1) == torch_logits.argmax(1)).mean())
    max_diff = float(np.abs(onnx_logits - torch_logits).max())
    print(f"ONNX vs PyTorch: label agreement={agree:.3f}, max logit diff={max_diff:.2e}")
    assert agree > 0.99, "ONNX export does not match the PyTorch model"

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment("cardio-audio-benchmark")
    with mlflow.start_run(run_name="final_CustomCNN_export"):
        mlflow.log_param("model", "CustomCNN")
        mlflow.log_param("n_windows", len(X))
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("seed", config.SEED)
        # Benchmark performance this export is based on (cross-validated, not train score)
        mlflow.log_metric("cv_recall_abnormal_mean", bench["recall_abnormal_mean"])
        mlflow.log_metric("cv_precision_abnormal_mean", bench["precision_abnormal_mean"])
        mlflow.log_metric("onnx_torch_agreement", agree)
        mlflow.log_metric("onnx_torch_max_logit_diff", max_diff)

        mlflow.log_artifact(str(out))  # the raw cardio_model.onnx file
        mlflow.onnx.log_model(          # + a registered model version
            onnx.load(str(out)),
            artifact_path="model",
            registered_model_name=REGISTERED_NAME,
        )
    print(f"Logged to MLflow and registered as '{REGISTERED_NAME}'")


if __name__ == "__main__":
    main()