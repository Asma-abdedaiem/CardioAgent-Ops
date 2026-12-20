
import os
import json
import httpx

from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request  
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse 

from guardrails import GuardrailError, read_upload_limited, sanitize_prompt, validate_upload  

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


@app.exception_handler(GuardrailError)  
async def guardrail_handler(request: Request, exc: GuardrailError):  
    return JSONResponse(  
        status_code=exc.status_code,  
        content={"error": exc.code, "message": exc.message},  
    )  

@app.get("/health")
def health():
    return {"status": "ok", "service": "api-gateway"}


@app.post("/analyze_pcg")
async def analyze_pcg(
    file: UploadFile = File(...),
    prompt: str = Form("Analyze this heart sound")
):
    audio_bytes = await read_upload_limited(file)  
    validate_upload(file.filename or "", audio_bytes, file.content_type)  
    clean_prompt = sanitize_prompt(prompt)  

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
                    data={"prompt": clean_prompt or ""} 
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
