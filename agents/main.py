# agents/main.py   ->  uvicorn agents.main:app --port 8002
import json
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import StreamingResponse
from agents.graph import graph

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
                else:
                    for node, update in chunk.items():
                        yield sse("step", {"node": node})
                        if update and update.get("error") and "final_report" not in update:
                            yield sse("error", {"message": update["error"]})
                        if update and "final_report" in update:
                            yield sse("final", update["final_report"])
        except Exception as e:
            import traceback
            print("========== LANGGRAPH FULL TRACEBACK ==========", flush=True)
            traceback.print_exc()
            print("================================================", flush=True)
            yield sse("error", {"message": str(e)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")