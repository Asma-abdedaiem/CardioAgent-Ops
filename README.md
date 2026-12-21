# CardioAgent

**AI decision support for heart-sound (PCG) analysis.** Upload a phonocardiogram
recording, ask a question, and CardioAgent returns a structured, guideline-grounded
report: a CNN classifies the heart sound as normal or abnormal, a RAG agent pulls the
relevant passages from the European Society of Cardiology (ESC) guidelines, and a
fine-tuned local LLM writes a validated report that cites those passages.

> ⚠️ **Not a medical device.** CardioAgent is a research and teaching project. Its
> output is decision support only and must never replace a clinician's judgement.

## How it works

```mermaid
flowchart LR
    U[Browser<br/>frontend/index.html] -- .wav + question --> GW
    subgraph Docker network
        GW[api-gateway :8000<br/>guardrails + SSE relay] --> ORC
        subgraph ORC[agent-orchestrator :8002 · LangGraph]
            A[1 · Audio agent] --> R[2 · Knowledge RAG agent] --> L[3 · Reasoning LLM agent]
        end
        A -- POST /predict --> AE[audio-engine :8001<br/>ONNX CNN]
        R -- vector search --> Q[(vector-db<br/>Qdrant)]
        L -- /api/generate --> O[llm-server<br/>Ollama · cardio-llm]
        AE -. inference logs .-> M[(mlflow :5000)]
    end
    ORC -- Server-Sent Events --> GW -- stream --> U
```

1. The **API gateway** validates the upload (real WAV, duration, sample rate, not
   silent) and the question (length, prompt-injection patterns), then forwards it.
2. The **audio agent** sends the recording to the **audio engine**, which cuts it into
   5 s windows, turns each into a Mel spectrogram, scores it with a CNN, and
   averages the windows into one decision: `normal` or `abnormal` with a confidence.
3. The **knowledge RAG agent** builds a query from that label and the user's question
   and retrieves the closest ESC guideline excerpts from **Qdrant**.
4. The **reasoning LLM agent** prompts the fine-tuned model (served by **Ollama**)
   with the finding and the excerpts, forces a JSON schema, validates the answer
   (including that every citation points to a retrieved excerpt), retries once if
   needed, and falls back to a safe "inconclusive" report otherwise.
5. Progress (`step`), the `final` report, or an `error` stream back to the browser
   as Server-Sent Events.

Everything runs locally: no request, recording or model download leaves the machine.

## Repository layout

```
├── api/                    API gateway (FastAPI): guardrails.py + main.py
├── agents/                 Agent orchestrator (LangGraph): graph, nodes, prompts, schemas
├── audio_engine/
│   ├── src/                data prep, features, models, training, serving (app.py)
│   ├── artifacts/          manifest.csv + the served cardio_model.onnx(.data)
│   └── notebooks/          exploratory data analysis
├── rag_engine/             PDF chunking, indexing, retrieval, retrieval evaluation
├── frontend/index.html     Single-page web UI
├── models/Modelfile        Ollama recipe for the fine-tuned LLM (cardio-llm)
├── docker/                 One Dockerfile per service
├── docker-compose.yml      The full stack
├── scripts/                download_models.sh, import_colab_mlflow.py
├── tests/                  pytest suite
├── samples/                Example recordings and example streamed reports
├── experiments/            Archived Colab results and an MLflow backup
└── requirements/           Requirement file for the orchestrator image
```

## Quick start

**Prerequisites:** Docker with Compose v2, and an NVIDIA GPU with the NVIDIA
Container Toolkit for the LLM (without one, use `MOCK_LLM=true`, see below).

### 1. Put the local-only files in place

They are large or licensed, so they are not in git:

| What | Where |
|---|---|
| Fine-tuned LLM weights | `models/cardioagent.gguf` |
| Embedding model (run `bash scripts/download_models.sh`) | `models/multilingual-e5-small/` |
| ESC guideline PDFs (names in `rag_engine/config.py`) | `rag_engine/docs/` |
| Raw datasets (training only) | `datasets/physionet/`, `datasets/pascal/` |

### 2. Start the stack

```bash
cp .env.example .env
docker compose up -d --build
docker compose ps        # wait until audio-engine, mlflow and llm-server are healthy
```

The orchestrator needs a few more seconds to load its libraries after it starts.
`docker compose logs agent-orchestrator` shows `Application startup complete` when ready.

### 3. Register the LLM in Ollama (first run only)

```bash
docker compose exec llm-server ollama create cardio-llm -f /models/Modelfile
```

No GPU? Set `MOCK_LLM=true` in `.env`: the whole pipeline runs with a canned report.

### 4. Build the guideline index (first run only)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r rag_engine/requirements.txt
EMBED_MODEL=models/multilingual-e5-small HF_HUB_OFFLINE=1 python -m rag_engine.embed_index
```

The index is stored in the `qdrant_data` volume and survives restarts.

### 5. Use it

Open `frontend/index.html` in a browser, choose a `.wav` from `samples/audio/`, ask a
question and run the analysis. The API docs are at http://localhost:8000/docs and the
MLflow UI at http://localhost:5000.

## Using the API

```bash
curl -N http://localhost:8000/analyze_pcg \
  -F "file=@samples/audio/pascal_extra_127_1306764300147_C2.wav;type=audio/wav" \
  -F "prompt=What follow-up does this finding need?"
```

The answer is an event stream:

```
event: step
data: {"node": "audio"}

event: step
data: {"node": "rag"}

event: step
data: {"node": "reasoning"}

event: final
data: {"audio_finding": "...", "confidence": ..., "summary": "...",
       "recommendations": [...], "cited_sources": [1, 2], "limitations": "..."}
```

Rejected input returns a JSON error instead, for example
`{"error": "too_short", "message": "Recording too short (0.4 s, minimum 1 s)."}`.