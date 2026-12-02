"""Audio-engine HTTP API (Service 3).

    POST /predict   multipart .wav  ->  ONE decision per recording
    GET  /health

serve.py holds the inference logic (CardioPredictor); this file only wraps it
in HTTP so the other containers can call it.

Run (from audio_engine/src):
    uvicorn app:app --host 0.0.0.0 --port 8001

/predict response. Keys 1-5 follow the contract already used by the other
services (agents/nodes.py + prompts.py read label and confidence; the mock in
agents/mocks/mock_audio.py shows the full shape). The rest are extras that
consumers can ignore:

    label          "normal" | "abnormal"
    confidence     probability of the PREDICTED label, in [0, 1]
    p_abnormal     mean P(abnormal) over the windows
    n_segments     number of 5 s windows used
    model_version  hash of the served .onnx (or CARDIO_MODEL_VERSION)
    rule, threshold, window_probs, latency_ms
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile

import config
import tracking
from serve import MODEL_PATH, CardioPredictor

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("audio-engine")


def _model_version() -> str:
    """Which model is really being served: env override, else hash of the file."""
    env = os.getenv("CARDIO_MODEL_VERSION")
    if env:
        return env
    return "onnx-" + hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:8]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ONNX session once. If the model file is missing the container
    # fails at startup (visible in `docker compose ps`) instead of at the
    # first request.
    app.state.predictor = CardioPredictor()
    app.state.model_version = _model_version()
    log.info("model loaded: %s (%s)", MODEL_PATH, app.state.model_version)
    yield


app = FastAPI(title="CardioAgent-Ops audio-engine", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "service": "audio-engine",
        "model_version": request.app.state.model_version,
    }


# Plain `def` (not async): inference is CPU-bound, so FastAPI runs it in a
# worker thread and the event loop stays free.
@app.post("/predict")
def predict(request: Request, background: BackgroundTasks, file: UploadFile = File(...)):
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")

    state = request.app.state
    try:
        out = state.predictor.predict(io.BytesIO(data))
    except ValueError as exc:  # e.g. recording shorter than MIN_RECORDING_SECONDS
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:  # noqa: BLE001 - undecodable / corrupt audio
        log.exception("inference failed")
        raise HTTPException(status_code=422, detail=f"could not process audio ({type(exc).__name__})")

    abnormal = out["label"] == config.LABEL_NAMES[config.POSITIVE_CLASS]
    p_abnormal = out["score"]  # = mean window probability while AGGREGATION == "mean"

    result = {
        "label": out["label"],
        "confidence": round(p_abnormal if abnormal else 1.0 - p_abnormal, 4),
        "p_abnormal": p_abnormal,
        "n_segments": out["n_windows"],
        "model_version": state.model_version,
        # extras
        "rule": out["rule"],
        "threshold": out["threshold"],
        "window_probs": out["window_probs"],
        "latency_ms": out["latency_ms"],
    }

    # Runs after the response is sent: MLflow can be slow or down without
    # affecting the caller. Only a hash of the audio is recorded.
    background.add_task(tracking.log_inference, result, hashlib.sha256(data).hexdigest())
    return result