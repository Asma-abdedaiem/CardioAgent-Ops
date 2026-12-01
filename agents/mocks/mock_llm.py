# agents/mocks/mock_llm.py   ->  uvicorn agents.mocks.mock_llm:app --port 11434
import json, asyncio
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
app = FastAPI()

FAKE = json.dumps({
    "audio_finding": "abnormal", "confidence": 0.91,
    "summary": "The recording shows an abnormal heart sound pattern consistent with a murmur [1].",
    "recommendations": ["Echocardiography is recommended [1]."],
    "cited_sources": [1],
    "limitations": "Decision support only, not a diagnosis."})

@app.post("/api/generate")
async def generate(body: dict):
    async def gen():
        for i in range(0, len(FAKE), 6):          # fake tokens of 6 characters
            await asyncio.sleep(0.03)
            yield json.dumps({"response": FAKE[i:i+6], "done": False}) + "\n"
        yield json.dumps({"response": "", "done": True}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson")