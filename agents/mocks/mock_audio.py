# agents/mocks/mock_audio.py   ->  uvicorn agents.mocks.mock_audio:app --port 8001
from fastapi import FastAPI, UploadFile
app = FastAPI()

@app.post("/predict")
async def predict(file: UploadFile):
    return {"label": "abnormal", "confidence": 0.91, "p_abnormal": 0.91,
            "n_segments": 6, "model_version": "mock"}

@app.get("/health")
def health(): return {"status": "ok"}