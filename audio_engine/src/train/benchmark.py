"""Run the 5 models across 3 folds and log everything to MLflow."""
from __future__ import annotations

import json
import random
import time

import mlflow
import numpy as np
import torch

import config
from data.loaders import load_vectors, load_images, load_waveforms
from models.classical import train_decision_tree, train_svm
from models.custom_cnn import train_custom_cnn
from models.resnet_transfer import train_resnet_transfer
from models.transformer_cnn import train_transformer_cnn

MODEL_NAMES = ["DecisionTree", "SVM", "CustomCNN", "ResNetTransfer", "TransformerCNN"]

# Logged to MLflow for the report. These mirror the values hardcoded in each
# trainer: if you change a trainer, change the matching entry here.
HPARAMS = {
    "DecisionTree": {"input": "mfcc_zcr_42", "max_depth": 12,
                     "min_samples_leaf": 5, "class_weight": "balanced"},
    "SVM": {"input": "mfcc_zcr_42", "kernel": "rbf", "C": 1.0,
            "gamma": "scale", "class_weight": "balanced"},
    "CustomCNN": {"input": "mel_64x157", "epochs": 12, "lr": 1e-3,
                  "batch_size": 32, "optimizer": "adam", "loss": "weighted_ce"},
    "ResNetTransfer": {"input": "mel_64x157", "backbone": "resnet18",
                       "pretrained": True, "epochs": 12, "lr": 1e-3,
                       "batch_size": 32, "optimizer": "adam", "loss": "weighted_ce"},
    "TransformerCNN": {"input": "raw_waveform_10000", "epochs": 10, "lr": 5e-4,
                       "batch_size": 16, "optimizer": "adam", "loss": "weighted_ce"},
}


def set_seed(seed: int) -> None:
    """Make the neural-network runs repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def timed_run(name: str, fold_idx: int, fn, *args) -> dict[str, float]:
    """One nested MLflow run: params, training time, metrics (incl. confusion counts)."""
    with mlflow.start_run(run_name=f"{name}_fold{fold_idx + 1}", nested=True):
        set_seed(config.SEED)
        mlflow.log_param("model", name)
        mlflow.log_param("fold", fold_idx + 1)
        mlflow.log_params(HPARAMS[name])

        t0 = time.perf_counter()
        m = fn(*args)
        m["train_time_s"] = time.perf_counter() - t0

        mlflow.log_metrics(m)
        print(f"  {name:15s} recall={m['recall_abnormal']:.3f}  "
              f"precision={m['precision_abnormal']:.3f}  "
              f"fn={m['fn']}  fp={m['fp']}  time={m['train_time_s']:.0f}s")
        return m


def run_fold(fold_idx: int) -> dict[str, dict]:
    print(f"\n===== Fold {fold_idx + 1}/{config.N_FOLDS} =====")

    # classical
    Xtr_v, ytr_v = load_vectors(fold_idx, "train 66")
    Xte_v, yte_v = load_vectors(fold_idx, "test 34")

    # images
    Xtr_i, ytr_i = load_images(fold_idx, "train 66")
    Xte_i, yte_i = load_images(fold_idx, "test 34")

    # waveforms
    Xtr_w, ytr_w = load_waveforms(fold_idx, "train 66")
    Xte_w, yte_w = load_waveforms(fold_idx, "test 34")

    results = {}
    results["DecisionTree"] = timed_run(
        "DecisionTree", fold_idx, train_decision_tree, Xtr_v, ytr_v, Xte_v, yte_v)
    results["SVM"] = timed_run(
        "SVM", fold_idx, train_svm, Xtr_v, ytr_v, Xte_v, yte_v)
    results["CustomCNN"] = timed_run(
        "CustomCNN", fold_idx, train_custom_cnn, Xtr_i, ytr_i, Xte_i, yte_i)
    results["ResNetTransfer"] = timed_run(
        "ResNetTransfer", fold_idx, train_resnet_transfer, Xtr_i, ytr_i, Xte_i, yte_i)
    results["TransformerCNN"] = timed_run(
        "TransformerCNN", fold_idx, train_transformer_cnn, Xtr_w, ytr_w, Xte_w, yte_w)
    return results


def summarise(runs: list[dict]) -> dict[str, float]:
    """Mean/std over the folds, plus confusion counts summed over the folds."""
    def mean(key):
        return float(np.mean([r[key] for r in runs]))

    recalls = [r["recall_abnormal"] for r in runs]
    return {
        "recall_abnormal_mean": float(np.mean(recalls)),
        "recall_abnormal_std": float(np.std(recalls)),
        "precision_abnormal_mean": mean("precision_abnormal"),
        "f1_abnormal_mean": mean("f1_abnormal"),
        "accuracy_mean": mean("accuracy"),
        "train_time_s_mean": mean("train_time_s"),
        "tn_total": int(sum(r["tn"] for r in runs)),
        "fp_total": int(sum(r["fp"] for r in runs)),
        "fn_total": int(sum(r["fn"] for r in runs)),
        "tp_total": int(sum(r["tp"] for r in runs)),
    }


def main():
    set_seed(config.SEED)
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment("cardio-audio-benchmark")

    all_results = {name: [] for name in MODEL_NAMES}

    with mlflow.start_run(run_name="3fold_full_benchmark"):
        mlflow.log_param("n_folds", config.N_FOLDS)
        mlflow.log_param("seed", config.SEED)
        mlflow.log_param("device", "cuda" if torch.cuda.is_available() else "cpu")

        for fold_idx in range(config.N_FOLDS):
            fold_res = run_fold(fold_idx)
            for name, metrics in fold_res.items():
                all_results[name].append(metrics)

        print("\n" + "=" * 78)
        print("MEAN over folds  (selection criterion = Recall on abnormal)")
        print("=" * 78)

        summary = {}
        for name, runs in all_results.items():
            s = summarise(runs)
            summary[name] = s
            print(f"{name:15s} Recall={s['recall_abnormal_mean']:.3f}±{s['recall_abnormal_std']:.3f}  "
                  f"Prec={s['precision_abnormal_mean']:.3f}  F1={s['f1_abnormal_mean']:.3f}  "
                  f"Acc={s['accuracy_mean']:.3f}  FN={s['fn_total']}  FP={s['fp_total']}  "
                  f"time={s['train_time_s_mean']:.0f}s")
            mlflow.log_metric(f"{name}_recall_mean", s["recall_abnormal_mean"])
            mlflow.log_metric(f"{name}_recall_std", s["recall_abnormal_std"])
            mlflow.log_metric(f"{name}_precision_mean", s["precision_abnormal_mean"])
            mlflow.log_metric(f"{name}_f1_mean", s["f1_abnormal_mean"])

        best_name = max(summary, key=lambda n: summary[n]["recall_abnormal_mean"])
        print(f"\n>>> BEST MODEL: {best_name} "
              f"(Recall={summary[best_name]['recall_abnormal_mean']:.3f}, "
              f"Precision={summary[best_name]['precision_abnormal_mean']:.3f})")
        mlflow.log_param("best_model", best_name)

        out = config.ARTIFACTS_DIR / "benchmark_summary.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"best_model": best_name, "models": summary}, indent=2))
        mlflow.log_artifact(str(out))
        print(f"Summary saved → {out}")


if __name__ == "__main__":
    main()