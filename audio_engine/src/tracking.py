"""Inference tracking: one MLflow run per /predict call.

What is logged (experiment "cardio-inference" on the MLflow server):
  tags    : service, label, audio_sha256, model_version
  params  : rule, threshold, model_version
  metrics : p_abnormal, confidence, is_abnormal, latency_ms, n_windows,
            p_window_max, p_window_min
  artifact: window_probs.json (probability of every 5 s window)

Privacy: the audio itself and its filename are NEVER sent to MLflow, only a
SHA-256 of the bytes (enough to say "same recording" without exposing it).

Robustness: tracking runs AFTER the HTTP response (FastAPI BackgroundTasks)
and never raises. If MLflow is down, /predict still answers; a warning is
logged. Short HTTP timeout/retries so a dead server cannot pile up threads.

Set CARDIO_TRACK_INFERENCE=0 to disable (unit tests, CI without MLflow).
"""
from __future__ import annotations

import logging
import os
import threading
import time

# Must be set before the first MLflow HTTP call (defaults are 120 s / 7 retries).
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")

from mlflow.entities import Metric, Param  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

import config  # noqa: E402

EXPERIMENT = os.getenv("CARDIO_INFERENCE_EXPERIMENT", "cardio-inference")
ENABLED = os.getenv("CARDIO_TRACK_INFERENCE", "1") != "0"

log = logging.getLogger("audio-engine.tracking")

# MlflowClient (not the global mlflow.start_run API): background tasks run in
# a thread pool, and the client has no hidden "active run" state to share.
_lock = threading.Lock()
_client: MlflowClient | None = None
_exp_id: str | None = None


def _client_and_experiment() -> tuple[MlflowClient, str]:
    """Create the client / experiment once; retried on the next call if it fails."""
    global _client, _exp_id
    with _lock:
        if _client is None:
            _client = MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
        if _exp_id is None:
            exp = _client.get_experiment_by_name(EXPERIMENT)
            _exp_id = exp.experiment_id if exp else _client.create_experiment(EXPERIMENT)
        return _client, _exp_id


def log_inference(result: dict, audio_sha256: str) -> None:
    """Log one prediction. `result` is the dict returned by POST /predict."""
    if not ENABLED:
        return

    client, run_id = None, None
    try:
        client, exp_id = _client_and_experiment()
        ts = int(time.time() * 1000)
        probs = result["window_probs"]
        is_abnormal = int(result["label"] == config.LABEL_NAMES[config.POSITIVE_CLASS])

        run = client.create_run(
            exp_id,
            run_name=f"predict_{audio_sha256[:8]}",
            tags={
                "service": "audio-engine",
                "label": result["label"],
                "audio_sha256": audio_sha256,
                "model_version": result["model_version"],
            },
        )
        run_id = run.info.run_id

        metrics = {
            "p_abnormal": result["p_abnormal"],
            "confidence": result["confidence"],
            "is_abnormal": is_abnormal,          # mean over runs = abnormal rate
            "latency_ms": result["latency_ms"],
            "n_windows": result["n_segments"],
            "p_window_max": max(probs),
            "p_window_min": min(probs),
        }
        client.log_batch(
            run_id,
            metrics=[Metric(k, float(v), ts, 0) for k, v in metrics.items()],
            params=[
                Param("rule", str(result["rule"])),
                Param("threshold", str(result["threshold"])),
                Param("model_version", str(result["model_version"])),
            ],
        )
        client.log_dict(run_id, {"window_probs": probs}, "window_probs.json")
        client.set_terminated(run_id, "FINISHED")
    except Exception as exc:  # noqa: BLE001 - tracking must never break serving
        log.warning("MLflow inference logging failed: %s: %s", type(exc).__name__, exc)
        if client is not None and run_id is not None:
            try:
                client.set_terminated(run_id, "FAILED")
            except Exception:  # noqa: BLE001
                pass