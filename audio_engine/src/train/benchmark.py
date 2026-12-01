
"""Run the 5 models across 3 fixed folds and compare CustomCNN experiments.

The original train 66 / test 34 folders are NOT modified.
Selection criterion: mean recording-level abnormal recall.
"""
from __future__ import annotations

import json
import random
import time

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch

import config
from data.loaders import (
    load_vectors,
    load_images,
    load_waveforms,
    load_recording_ids,
)
from models.classical import train_decision_tree, train_svm
from models.custom_cnn import train_custom_cnn
from models.resnet_transfer import train_resnet_transfer
from models.transformer_cnn import train_transformer_cnn


SELECTION_METRIC = "rec_recall_abnormal_mean"

# Keep the existing baseline settings for the other models.
BASE_HPARAMS = {
    "DecisionTree": {
        "input": "mfcc_zcr_42",
        "max_depth": 12,
        "min_samples_leaf": 5,
        "class_weight": "balanced",
    },
    "SVM": {
        "input": "mfcc_zcr_42",
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
        "class_weight": "balanced",
        "probability": True,
    },
    "ResNetTransfer": {
        "input": "mel_64x157",
        "backbone": "resnet18",
        "pretrained": True,
        "epochs": 12,
        "lr": 1e-3,
        "batch_size": 32,
        "optimizer": "adam",
        "loss": "weighted_ce",
    },
    "TransformerCNN": {
        "input": "raw_waveform_10000",
        "epochs": 10,
        "lr": 5e-4,
        "batch_size": 16,
        "optimizer": "adam",
        "loss": "weighted_ce",
    },
}

# Each experiment changes ONE parameter relative to the baseline.
CUSTOM_CNN_EXPERIMENTS = {
    "CustomCNN_baseline": {
        "epochs": 12,
        "lr": 1e-3,
        "batch_size": 32,
        "abnormal_weight_factor": 1.0,
    },
    "CustomCNN_lr_5e-4": {
        "epochs": 12,
        "lr": 5e-4,
        "batch_size": 32,
        "abnormal_weight_factor": 1.0,
    },
    "CustomCNN_lr_1e-4": {
        "epochs": 12,
        "lr": 1e-4,
        "batch_size": 32,
        "abnormal_weight_factor": 1.0,
    },
    "CustomCNN_batch_16": {
        "epochs": 12,
        "lr": 1e-3,
        "batch_size": 16,
        "abnormal_weight_factor": 1.0,
    },
    "CustomCNN_batch_64": {
        "epochs": 12,
        "lr": 1e-3,
        "batch_size": 64,
        "abnormal_weight_factor": 1.0,
    },
    "CustomCNN_epochs_20": {
        "epochs": 20,
        "lr": 1e-3,
        "batch_size": 32,
        "abnormal_weight_factor": 1.0,
    },
    "CustomCNN_abnormal_weight_1.5": {
        "epochs": 12,
        "lr": 1e-3,
        "batch_size": 32,
        "abnormal_weight_factor": 1.5,
    },
}

CANDIDATE_NAMES = [
    "DecisionTree",
    "SVM",
    *CUSTOM_CNN_EXPERIMENTS.keys(),
    "ResNetTransfer",
    "TransformerCNN",
]

HPARAMS = {
    **BASE_HPARAMS,
    **{
        name: {
            "input": "mel_64x157",
            "optimizer": "adam",
            "loss": "weighted_ce",
            **params,
        }
        for name, params in CUSTOM_CNN_EXPERIMENTS.items()
    },
}


def set_seed(seed: int) -> None:
    """Make runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def timed_run(
    run_name: str,
    model_name: str,
    fold_idx: int,
    fn,
    *args,
    params: dict | None = None,
    **kwargs,
) -> dict[str, float]:
    """Run one model/configuration on one fold and log its results."""
    with mlflow.start_run(
        run_name=f"{run_name}_fold{fold_idx + 1}",
        nested=True,
    ):
        set_seed(config.SEED)

        mlflow.log_param("model", model_name)
        mlflow.log_param("configuration", run_name)
        mlflow.log_param("fold", fold_idx + 1)

        if params:
            mlflow.log_params(params)

        start = time.perf_counter()
        metrics = fn(*args, **kwargs)
        metrics["train_time_s"] = time.perf_counter() - start

        mlflow.log_metrics(metrics)

        print(
            f"  {run_name:38s} "
            f"recording recall={metrics['rec_recall_abnormal']:.3f} "
            f"precision={metrics['rec_precision_abnormal']:.3f} "
            f"FN={metrics['rec_fn']} FP={metrics['rec_fp']} "
            f"| window recall={metrics['recall_abnormal']:.3f} "
            f"| time={metrics['train_time_s']:.0f}s"
        )

        return metrics


def run_fold(fold_idx: int) -> dict[str, dict]:
    print(f"\n===== Fold {fold_idx + 1}/{config.N_FOLDS} =====")

    # Load the original train 66 / test 34 data.
    Xtr_v, ytr_v = load_vectors(fold_idx, "train 66")
    Xte_v, yte_v = load_vectors(fold_idx, "test 34")

    Xtr_i, ytr_i = load_images(fold_idx, "train 66")
    Xte_i, yte_i = load_images(fold_idx, "test 34")

    Xtr_w, ytr_w = load_waveforms(fold_idx, "train 66")
    Xte_w, yte_w = load_waveforms(fold_idx, "test 34")

    # Recording ID of every test window.
    rec_te = load_recording_ids(fold_idx, "test 34")

    assert len(rec_te) == len(yte_v) == len(yte_i) == len(yte_w), (
        "The .data / .png / .wav test files are not aligned."
    )

    results = {}

    # Classical models: unchanged baseline configurations.
    results["DecisionTree"] = timed_run(
        "DecisionTree",
        "DecisionTree",
        fold_idx,
        train_decision_tree,
        Xtr_v, ytr_v, Xte_v, yte_v, rec_te,
        params=BASE_HPARAMS["DecisionTree"],
    )

    results["SVM"] = timed_run(
        "SVM",
        "SVM",
        fold_idx,
        train_svm,
        Xtr_v, ytr_v, Xte_v, yte_v, rec_te,
        params=BASE_HPARAMS["SVM"],
    )

    # CustomCNN: run every hyperparameter configuration.
    for experiment_name, hparams in CUSTOM_CNN_EXPERIMENTS.items():
        results[experiment_name] = timed_run(
            experiment_name,
            "CustomCNN",
            fold_idx,
            train_custom_cnn,
            Xtr_i, ytr_i, Xte_i, yte_i, rec_te,
            params={
                "input": "mel_64x157",
                "optimizer": "adam",
                "loss": "weighted_ce",
                **hparams,
            },
            **hparams,
        )

    # Other neural models: unchanged baseline configurations.
    results["ResNetTransfer"] = timed_run(
        "ResNetTransfer",
        "ResNetTransfer",
        fold_idx,
        train_resnet_transfer,
        Xtr_i, ytr_i, Xte_i, yte_i, rec_te,
        params=BASE_HPARAMS["ResNetTransfer"],
    )

    results["TransformerCNN"] = timed_run(
        "TransformerCNN",
        "TransformerCNN",
        fold_idx,
        train_transformer_cnn,
        Xtr_w, ytr_w, Xte_w, yte_w, rec_te,
        params=BASE_HPARAMS["TransformerCNN"],
    )

    return results


def summarise(runs: list[dict]) -> dict[str, float]:
    """Calculate mean/std across folds and total confusion counts."""
    out = {}

    for prefix in ("", "rec_"):
        recalls = [r[f"{prefix}recall_abnormal"] for r in runs]

        out[f"{prefix}recall_abnormal_mean"] = float(np.mean(recalls))
        out[f"{prefix}recall_abnormal_std"] = float(np.std(recalls))

        for key in ("precision_abnormal", "f1_abnormal", "accuracy"):
            out[f"{prefix}{key}_mean"] = float(
                np.mean([r[f"{prefix}{key}"] for r in runs])
            )

        for count in ("tn", "fp", "fn", "tp"):
            out[f"{prefix}{count}_total"] = int(
                sum(r[f"{prefix}{count}"] for r in runs)
            )

    out["train_time_s_mean"] = float(
        np.mean([r["train_time_s"] for r in runs])
    )

    return out


def create_plots(summary: dict, all_results: dict, best_name: str):
    """Save comparison and confusion-matrix plots."""
    plots_dir = config.ARTIFACTS_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: mean recording-level abnormal recall, with fold standard deviation.
    ordered = sorted(
        summary,
        key=lambda name: summary[name]["rec_recall_abnormal_mean"],
        reverse=True,
    )

    means = [
        summary[name]["rec_recall_abnormal_mean"]
        for name in ordered
    ]
    stds = [
        summary[name]["rec_recall_abnormal_std"]
        for name in ordered
    ]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(range(len(ordered)), means, yerr=stds, capsize=4)
    ax.set_xticks(range(len(ordered)))
    ax.set_xticklabels(ordered, rotation=45, ha="right")
    ax.set_ylabel("Recording-level abnormal recall")
    ax.set_title("Model and hyperparameter comparison")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()

    recall_plot = plots_dir / "recording_recall_comparison.png"
    fig.savefig(recall_plot, dpi=150)
    plt.close(fig)

    # Plot 2: confusion matrix for the best candidate, summed over folds.
    best = summary[best_name]
    matrix = np.array([
        [best["rec_tn_total"], best["rec_fp_total"]],
        [best["rec_fn_total"], best["rec_tp_total"]],
    ])

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Abnormal"])
    ax.set_yticklabels(["Normal", "Abnormal"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Recording-level confusion matrix: {best_name}")

    for row in range(2):
        for col in range(2):
            ax.text(
                col, row, str(matrix[row, col]),
                ha="center", va="center",
            )

    fig.tight_layout()

    confusion_plot = plots_dir / "best_model_confusion_matrix.png"
    fig.savefig(confusion_plot, dpi=150)
    plt.close(fig)

    return [recall_plot, confusion_plot]


def main():
    set_seed(config.SEED)

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment("cardio-audio-benchmark")

    all_results = {name: [] for name in CANDIDATE_NAMES}

    with mlflow.start_run(run_name="3fold_hyperparameter_experiments"):
        mlflow.log_param("n_folds", config.N_FOLDS)
        mlflow.log_param("seed", config.SEED)
        mlflow.log_param(
            "device",
            "cuda" if torch.cuda.is_available() else "cpu",
        )
        mlflow.log_param(
            "recording_aggregation",
            "mean_probability_threshold_0.5",
        )
        mlflow.log_param("selection_metric", SELECTION_METRIC)
        mlflow.log_param("fold_split", "existing train 66 / test 34")

        # Execute every candidate on every existing fold.
        for fold_idx in range(config.N_FOLDS):
            fold_results = run_fold(fold_idx)

            for name, metrics in fold_results.items():
                all_results[name].append(metrics)

        print("\n" + "=" * 100)
        print(f"MEAN OVER FOLDS — selection: {SELECTION_METRIC}")
        print("=" * 100)

        summary = {}

        for name, runs in all_results.items():
            stats = summarise(runs)
            summary[name] = stats

            print(
                f"{name:38s} "
                f"recording recall="
                f"{stats['rec_recall_abnormal_mean']:.3f}"
                f" ± {stats['rec_recall_abnormal_std']:.3f} "
                f"precision={stats['rec_precision_abnormal_mean']:.3f} "
                f"F1={stats['rec_f1_abnormal_mean']:.3f} "
                f"FN={stats['rec_fn_total']} "
                f"FP={stats['rec_fp_total']} "
                f"| window recall={stats['recall_abnormal_mean']:.3f}"
            )

            # Log summary metrics to the parent MLflow run.
            mlflow.log_metric(
                f"{name}_rec_recall_mean",
                stats["rec_recall_abnormal_mean"],
            )
            mlflow.log_metric(
                f"{name}_rec_recall_std",
                stats["rec_recall_abnormal_std"],
            )
            mlflow.log_metric(
                f"{name}_rec_precision_mean",
                stats["rec_precision_abnormal_mean"],
            )
            mlflow.log_metric(
                f"{name}_rec_f1_mean",
                stats["rec_f1_abnormal_mean"],
            )
            mlflow.log_metric(
                f"{name}_window_recall_mean",
                stats["recall_abnormal_mean"],
            )

        # Select the best candidate using recording-level abnormal recall.
        best_name = max(
            summary,
            key=lambda name: summary[name][SELECTION_METRIC],
        )

        best_stats = summary[best_name]

        print("\n>>> BEST CANDIDATE:", best_name)
        print(
            f">>> Recording abnormal recall: "
            f"{best_stats['rec_recall_abnormal_mean']:.3f}"
        )
        print(
            f">>> Recording precision: "
            f"{best_stats['rec_precision_abnormal_mean']:.3f}"
        )

        mlflow.log_param("best_candidate", best_name)
        mlflow.log_metric(
            "best_recording_recall",
            best_stats["rec_recall_abnormal_mean"],
        )

        # Save the numerical results.
        config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        summary_path = (
            config.ARTIFACTS_DIR / "benchmark_summary.json"
        )

        summary_path.write_text(
            json.dumps(
                {
                    "best_candidate": best_name,
                    "selection_metric": SELECTION_METRIC,
                    "folds": config.N_FOLDS,
                    "models": summary,
                },
                indent=2,
            )
        )

        mlflow.log_artifact(str(summary_path))

        # Save plots and attach them to the parent MLflow run.
        plot_paths = create_plots(summary, all_results, best_name)

        for plot_path in plot_paths:
            mlflow.log_artifact(
                str(plot_path),
                artifact_path="plots",
            )

        print(f"\nSummary saved: {summary_path}")
        print("Plots saved:")
        for path in plot_paths:
            print(f"  {path}")


if __name__ == "__main__":
    main()
