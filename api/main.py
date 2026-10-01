import os
import httpx
from fastapi import FastAPI, File, UploadFile, HTTPException
from schemas import AnalysisResponse
from fastapi.middleware.cors import CORSMiddleware


AUDIO_ENGINE_URL = os.getenv("AUDIO_ENGINE_URL", "http://audio-engine:8001")
AGENT_ORCHESTRATOR_URL = os.getenv("AGENT_ORCHESTRATOR_URL", "http://agent-orchestrator:8002")

app = FastAPI(title="CardioAgent-Ops API Gateway", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/health")
def health():
    return {"status": "ok", "service": "api-gateway"}

@app.post("/analyze_pcg") # response_model=AnalysisResponse
async def analyze_pcg(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Seuls les fichiers .wav sont acceptés")
    """
    audio_bytes = await file.read()

    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            # 1) Inférence ONNX côté audio-engine
            r1 = await client.post(
                f"{AUDIO_ENGINE_URL}/predict",
                files={"file": (file.filename, audio_bytes, "audio/wav")},
            )
            r1.raise_for_status()
            audio_result = r1.json()

            # 2) Raisonnement multi-agents (RAG + LLM)
            r2 = await client.post(
                f"{AGENT_ORCHESTRATOR_URL}/reason",
                json={"filename": file.filename, "audio_result": audio_result},
            )
            r2.raise_for_status()
            agent_result = r2.json()

        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Service en aval indisponible : {exc}")

    return AnalysisResponse(
        filename=file.filename,
        prediction=audio_result["label"],
        confidence=audio_result["confidence"],
        report=agent_result["report"],
    )"""
    return file.filename