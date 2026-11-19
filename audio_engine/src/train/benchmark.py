"""Run the 5 models across 3 folds and log everything to MLflow."""
from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np

import config
from data.loaders import load_vectors, load_images, load_waveforms
from models.classical import train_decision_tree, train_svm
from models.custom_cnn import train_custom_cnn
from models.resnet_transfer import train_resnet_transfer
from models.transformer_cnn import train_transformer_cnn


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

    with mlflow.start_run(run_name=f"DecisionTree_fold{fold_idx+1}", nested=True):
        m = train_decision_tree(Xtr_v, ytr_v, Xte_v, yte_v)
        mlflow.log_metrics(m)
        results["DecisionTree"] = m
        print(f"  DecisionTree   recall={m['recall_abnormal']:.3f}")

    with mlflow.start_run(run_name=f"SVM_fold{fold_idx+1}", nested=True):
        m = train_svm(Xtr_v, ytr_v, Xte_v, yte_v)
        mlflow.log_metrics(m)
        results["SVM"] = m
        print(f"  SVM            recall={m['recall_abnormal']:.3f}")

    with mlflow.start_run(run_name=f"CustomCNN_fold{fold_idx+1}", nested=True):
        m = train_custom_cnn(Xtr_i, ytr_i, Xte_i, yte_i)
        mlflow.log_metrics(m)
        results["CustomCNN"] = m
        print(f"  CustomCNN      recall={m['recall_abnormal']:.3f}")

    with mlflow.start_run(run_name=f"ResNetTransfer_fold{fold_idx+1}", nested=True):
        m = train_resnet_transfer(Xtr_i, ytr_i, Xte_i, yte_i)
        mlflow.log_metrics(m)
        results["ResNetTransfer"] = m
        print(f"  ResNetTransfer recall={m['recall_abnormal']:.3f}")

    with mlflow.start_run(run_name=f"TransformerCNN_fold{fold_idx+1}", nested=True):
        m = train_transformer_cnn(Xtr_w, ytr_w, Xte_w, yte_w)
        mlflow.log_metrics(m)
        results["TransformerCNN"] = m
        print(f"  TransformerCNN recall={m['recall_abnormal']:.3f}")

    return results


def main():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment("cardio-audio-benchmark")

    all_results = {name: [] for name in [
        "DecisionTree", "SVM", "CustomCNN", "ResNetTransfer", "TransformerCNN"
    ]}

    with mlflow.start_run(run_name="3fold_full_benchmark"):
        mlflow.log_param("n_folds", config.N_FOLDS)
        mlflow.log_param("seed", config.SEED)
        mlflow.log_param("device", "cuda" if __import__("torch").cuda.is_available() else "cpu")

        for fold_idx in range(config.N_FOLDS):
            fold_res = run_fold(fold_idx)
            for name, metrics in fold_res.items():
                all_results[name].append(metrics)

        print("\n" + "=" * 65)
        print("MEAN ± STD  (selection criterion = Recall on abnormal)")
        print("=" * 65)

        summary = {}
        for name, runs in all_results.items():
            recalls = [r["recall_abnormal"] for r in runs]
            mean_rec = float(np.mean(recalls))
            std_rec = float(np.std(recalls))
            mean_acc = float(np.mean([r["accuracy"] for r in runs]))
            summary[name] = {
                "recall_abnormal_mean": mean_rec,
                "recall_abnormal_std": std_rec,
                "accuracy_mean": mean_acc,
            }
            print(f"{name:18s}  Recall={mean_rec:.3f}±{std_rec:.3f}   Acc={mean_acc:.3f}")
            mlflow.log_metric(f"{name}_recall_mean", mean_rec)
            mlflow.log_metric(f"{name}_recall_std", std_rec)

        best_name = max(summary, key=lambda n: summary[n]["recall_abnormal_mean"])
        print(f"\n>>> BEST MODEL: {best_name} "
              f"(Recall={summary[best_name]['recall_abnormal_mean']:.3f})")
        mlflow.log_param("best_model", best_name)

        out = config.ARTIFACTS_DIR / "benchmark_summary.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2))
        mlflow.log_artifact(str(out))
        print(f"Summary saved → {out}")


if __name__ == "__main__":
    main()