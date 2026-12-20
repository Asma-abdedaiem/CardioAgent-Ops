"""Agent-orchestrator HTTP API.

    POST /run      multipart (file=.wav, prompt=str) -> Server-Sent Events
    GET  /health

Run:  uvicorn agents.main:app --host 0.0.0.0 --port 8002
"""
import json
import logging

from fastapi import FastAPI, Form, UploadFile
from fastapi.responses import StreamingResponse

from agents.graph import graph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agent-orchestrator")

app = FastAPI(title="agent-orchestrator")


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/run")
async def run(file: UploadFile, prompt: str = Form("")):
    wav = await file.read()
    init = {"wav_bytes": wav, "user_prompt": prompt}

    async def event_stream():
        try:
            async for mode, chunk in graph.astream(init, stream_mode=["custom", "updates"]):
                if mode == "custom":
                    yield sse("token", chunk)
                    continue
                for node, update in chunk.items():
                    yield sse("step", {"node": node})
                    if not update:
                        continue
                    if update.get("error") and "final_report" not in update:
                        yield sse("error", {"message": update["error"]})
                    if "final_report" in update:
                        yield sse("final", update["final_report"])
        except Exception as e:
            logger.exception("LangGraph pipeline failed")
            yield sse("error", {"message": str(e)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")