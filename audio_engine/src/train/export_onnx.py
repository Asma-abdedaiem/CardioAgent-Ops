
"""Train the final model, inspect activations, and optionally export ONNX.

Run from audio_engine/src:

    python -m train.export_onnx --diagnose-only
    python -m train.export_onnx
"""

from __future__ import annotations

import argparse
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

import csv
import preprocess
from serve import windows_to_batch

EPOCHS = 12
REGISTERED_NAME = "cardio-model"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_benchmark() -> dict:
    """Read the benchmark winner and its metrics."""
    path = config.ARTIFACTS_DIR / "benchmark_summary.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Benchmark summary not found: {path}\n"
            "Run the benchmark first, or use --diagnose-only."
        )

    summary = json.loads(path.read_text())
    best = summary["best_model"]

    if best != "CustomCNN":
        raise SystemExit(
            f"Benchmark winner is {best}, but this script only builds "
            "CustomCNN. Update the script before exporting."
        )

    return summary["models"][best]


def train_final(X: np.ndarray, y: np.ndarray) -> CustomCNN:
    """Train CustomCNN on the supplied dataset."""
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Training device: {device}")

    model = CustomCNN().to(device)

    counts = np.bincount(y, minlength=2).astype(np.float32)

    if np.any(counts == 0):
        raise ValueError(
            f"Training data must contain both classes. Counts: {counts}"
        )

    weights = torch.tensor(
        counts.sum() / (2.0 * counts),
        device=device,
    )

    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(y),
        ),
        batch_size=32,
        shuffle=True,
    )

    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0.0

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()

            loss = criterion(model(xb), yb)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(xb)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"loss={total_loss / len(X):.4f}"
        )

    return model.cpu().eval()


def inspect_hidden_activations(
    model: CustomCNN,
    datasets: dict,
) -> None:
    """Inspect the Linear and ReLU classifier activations."""
    model.eval()

    for name, (images, labels) in datasets.items():
        linear_activations = []
        hidden_activations = []

        with torch.no_grad():
            for start in range(0, len(images), 32):
                xb = torch.from_numpy(
                    images[start:start + 32]
                ).float()

                features = model.features(xb)

                flattened = model.classifier[0](features)

                linear = model.classifier[1](flattened)

                hidden = model.classifier[2](linear)

                linear_activations.append(linear.numpy())
                hidden_activations.append(hidden.numpy())

        linear = np.concatenate(linear_activations, axis=0)
        hidden = np.concatenate(hidden_activations, axis=0)

        print(f"\n===== {name} =====")
        print("Samples:", len(images))
        print("Labels:", np.bincount(labels, minlength=2))

        print("\nBefore ReLU:")
        print("Shape:", linear.shape)
        print("Minimum:", float(linear.min()))
        print("Maximum:", float(linear.max()))
        print("Mean:", float(linear.mean()))
        print("Positive activations:", float(np.mean(linear > 0)))

        print("\nAfter ReLU:")
        print("Shape:", hidden.shape)
        print("Minimum:", float(hidden.min()))
        print("Maximum:", float(hidden.max()))
        print("Mean:", float(hidden.mean()))
        print("Positive activations:", float(np.mean(hidden > 0)))

        inactive = np.sum(
            np.all(hidden == 0, axis=0)
        )

        print("Completely inactive neurons:", int(inactive))


def export(
    model: nn.Module,
    path,
    height: int,
    width: int,
) -> None:
    """Export the trained model to ONNX."""
    dummy = torch.randn(
        1, 1, height, width
    )

    kwargs = dict(
        input_names=["mel"],
        output_names=["logits"],
        dynamic_axes={
            "mel": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=17,
    )

    try:
        torch.onnx.export(
            model,
            dummy,
            str(path),
            dynamo=False,
            **kwargs,
        )
    except Exception as exc:
        print(
            f"Legacy exporter failed ({type(exc).__name__}), "
            "trying dynamo exporter"
        )

        torch.onnx.export(
            model,
            dummy,
            str(path),
            dynamo=True,
            **kwargs,
        )


def load_training_data():
    """Load and combine the existing train/test partitions."""
    Xa, ya = load_images(0, "train 66")
    Xb, yb = load_images(0, "test 34")

    X = np.concatenate([Xa, Xb])
    y = np.concatenate([ya, yb])

    print(f"Training data: {len(X)} windows")
    print("Image shape:", X.shape[1:])
    print("Class counts:", np.bincount(y, minlength=2))

    return Xa, ya, Xb, yb, X, y


def diagnose_only(
    model: CustomCNN,
    Xa: np.ndarray,
    ya: np.ndarray,
    Xb: np.ndarray,
    yb: np.ndarray,
) -> None:
    """Inspect activations without exporting or registering a model."""
    inspect_hidden_activations(
        model,
        {
            "Training": (Xa, ya),
            "Test": (Xb, yb),
        },
    )
    inspect_wav_activations(model)

    print("\nDiagnostic complete.")
    print("No ONNX model was exported or overwritten.")
    print("No MLflow model was registered.")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--diagnose-only",
        action="store_true",
        help="Inspect activations without exporting the model.",
    )

    args = parser.parse_args()

    # The benchmark is needed only for the actual export workflow.
    bench = None

    if not args.diagnose_only:
        bench = read_benchmark()

    set_seed(config.SEED)

    Xa, ya, Xb, yb, X, y = load_training_data()

    model = train_final(X, y)

    if args.diagnose_only:
        diagnose_only(model, Xa, ya, Xb, yb)
        return

    # Export only in normal mode.
    config.ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    out = config.ARTIFACTS_DIR / "cardio_model.onnx"

    export(
        model,
        out,
        X.shape[2],
        X.shape[3],
    )

    print(f"Saved {out}")

    # Compare ONNX and PyTorch predictions.
    session = ort.InferenceSession(
        str(out),
        providers=["CPUExecutionProvider"],
    )

    sample = X[:200]

    onnx_logits = session.run(
        None,
        {"mel": sample},
    )[0]

    with torch.no_grad():
        torch_logits = model(
            torch.from_numpy(sample)
        ).numpy()

    agreement = float(
        (
            onnx_logits.argmax(1)
            == torch_logits.argmax(1)
        ).mean()
    )

    max_diff = float(
        np.abs(onnx_logits - torch_logits).max()
    )

    print(
        f"ONNX vs PyTorch: "
        f"label agreement={agreement:.3f}, "
        f"max logit diff={max_diff:.2e}"
    )

    assert agreement > 0.99, (
        "ONNX export does not match the PyTorch model"
    )

    # Register the model in MLflow.
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)

    mlflow.set_experiment("cardio-audio-benchmark")

    with mlflow.start_run(
        run_name="final_CustomCNN_export"
    ):
        mlflow.log_param("model", "CustomCNN")
        mlflow.log_param("n_windows", len(X))
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("seed", config.SEED)

        mlflow.log_metric(
            "cv_recall_abnormal_mean",
            bench["recall_abnormal_mean"],
        )

        mlflow.log_metric(
            "cv_precision_abnormal_mean",
            bench["precision_abnormal_mean"],
        )

        mlflow.log_metric(
            "onnx_torch_agreement",
            agreement,
        )

        mlflow.log_metric(
            "onnx_torch_max_logit_diff",
            max_diff,
        )

        mlflow.log_artifact(str(out))

        mlflow.onnx.log_model(
            onnx.load(str(out)),
            artifact_path="model",
            registered_model_name=REGISTERED_NAME,
        )

    print(
        f"Logged to MLflow and registered as "
        f"'{REGISTERED_NAME}'"
    )

def inspect_wav_activations(model):
    model.eval()

    with open(config.MANIFEST_PATH, newline="") as f:
        records = list(csv.DictReader(f))

    selected = (
        [r for r in records if r["label_name"] == "normal"][:3]
        + [r for r in records if r["label_name"] == "abnormal"][:3]
    )

    print("\n===== REAL WAV INFERENCE INPUTS =====")

    with torch.no_grad():
        for record in selected:
            path = config.audio_path(record["path"])

            windows = preprocess.preprocess_file(path)
            X = windows_to_batch(windows)[:1]

            xb = torch.from_numpy(X).float()

            features = model.features(xb)
            flattened = model.classifier[0](features)
            linear = model.classifier[1](flattened)
            hidden = model.classifier[2](linear)
            logits = model(xb)

            print(f"\n{record['label_name']}: {record['path']}")
            print("Windows:", len(windows))
            print("Input mean:", float(X.mean()))
            print("Input std:", float(X.std()))
            print("Linear min:", float(linear.min()))
            print("Linear max:", float(linear.max()))
            print("Positive neurons:", int((linear > 0).sum()))
            print("Active after ReLU:", int((hidden > 0).sum()))
            print("Logits:", logits.numpy().tolist())


if __name__ == "__main__":
    main()
