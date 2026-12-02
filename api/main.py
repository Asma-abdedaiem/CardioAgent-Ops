
import os
import json
import httpx

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

AGENT_ORCHESTRATOR_URL = os.getenv(
    "AGENT_ORCHESTRATOR_URL",
    "http://agent-orchestrator:8002"
)

app = FastAPI(
    title="CardioAgent-Ops API Gateway",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok", "service": "api-gateway"}


@app.post("/analyze_pcg")
async def analyze_pcg(
    file: UploadFile = File(...),
    prompt: str = Form("Analyze this heart sound")
):
    if not file.filename or not file.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Only .wav files are accepted"
        )

    audio_bytes = await file.read()

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")

    async def event_stream():
        async with httpx.AsyncClient(timeout=None) as client:
            try:
                async with client.stream(
                    "POST",
                    f"{AGENT_ORCHESTRATOR_URL}/run",
                    files={
                        "file": (
                            file.filename,
                            audio_bytes,
                            "audio/wav"
                        )
                    },
                    data={"prompt": prompt}
                ) as response:

                    if response.status_code != 200:
                        body = await response.aread()
                        yield (
                            "event: error\n"
                            f"data: {json.dumps({'message': body.decode(errors='replace')})}\n\n"
                        )
                        yield "event: done\ndata: {}\n\n"
                        return

                    async for chunk in response.aiter_text():
                        yield chunk

            except httpx.HTTPError as exc:
                yield (
                    "event: error\n"
                    f"data: {json.dumps({'message': str(exc)})}\n\n"
                )
                yield "event: done\ndata: {}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )
