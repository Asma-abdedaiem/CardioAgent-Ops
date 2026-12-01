"""Log the Colab benchmark results on the MLflow server (summary replay).

The 5-model benchmark was trained on Google Colab, where the MLflow server
running on a laptop is not reachable. This script reads benchmark_summary.json
(the cross-validated results written by benchmark.py) and creates on the
server:

    parent run  "3fold_benchmark_summary_replay"
      |-- nested run DecisionTree      (params + metrics)
      |-- nested run SVM
      |-- nested run CustomCNN         (is_best = True)
      |-- nested run ResNetTransfer
      `-- nested run TransformerCNN

Nothing is retrained and no number is invented: every value comes from the
JSON file. Every run carries tags saying it is a replay, and these runs hold
the mean over the 3 folds, not the 15 individual fold runs (those stay in the
Colab MLflow store).

Run from audio_engine/src (inside the audio-engine container):
    PYTHONPATH=. python train/log_benchmark_summary.py
"""
from __future__ import annotations

import json

import mlflow

import config
from benchmark import HPARAMS  # single source of truth for the hyper-parameters

EXPERIMENT = "cardio-audio-benchmark"

# Put on every run so nobody mistakes a replay for a live training run.
REPLAY_TAGS = {
    "origin": "replayed_from_benchmark_summary_json",
    "trained_on": "google_colab_t4",
    "granularity": "mean_over_3_folds",
}


def main() -> None:
    path = config.ARTIFACTS_DIR / "benchmark_summary.json"
    data = json.loads(path.read_text())
    best, models = data["best_model"], data["models"]

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name="3fold_benchmark_summary_replay"):
        mlflow.set_tags(REPLAY_TAGS)
        mlflow.log_param("n_folds", config.N_FOLDS)
        mlflow.log_param("seed", config.SEED)
        mlflow.log_param("selection_criterion",
                         data.get("selection_metric", "recall_abnormal_mean"))
        mlflow.log_param("best_model", best)

        for name, summary in models.items():
            # same metric names as the live benchmark used on the parent run,
            # so the runs can be compared side by side in the UI
            for key, short in (("recall_abnormal_mean", "recall_mean"),
                               ("recall_abnormal_std", "recall_std"),
                               ("precision_abnormal_mean", "precision_mean"),
                               ("f1_abnormal_mean", "f1_mean")):
                mlflow.log_metric(f"{name}_{short}", summary[key])             # per window
                if f"rec_{key}" in summary:                                    # per recording
                    mlflow.log_metric(f"{name}_rec_{short}", summary[f"rec_{key}"])

            with mlflow.start_run(run_name=name, nested=True):
                mlflow.set_tags(REPLAY_TAGS)
                mlflow.set_tag("is_best", str(name == best))
                mlflow.log_param("model", name)
                mlflow.log_params(HPARAMS.get(name, {}))
                mlflow.log_metrics(summary)
            shown = summary.get("rec_recall_abnormal_mean", summary["recall_abnormal_mean"])
            print(f"  logged {name:15s} recall={shown:.3f}"
                  f"{'   <- best' if name == best else ''}")

        mlflow.log_artifact(str(path))  # the raw JSON, for traceability

    print(f"\nReplay logged to {config.MLFLOW_TRACKING_URI} "
          f"(experiment '{EXPERIMENT}'). Best model: {best}")


if __name__ == "__main__":
    main()