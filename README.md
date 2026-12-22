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
    U["Browser (frontend/index.html)"] -->|".wav + question"| GW

    subgraph Docker Network
        GW["api-gateway :8000"] --> ORC

        subgraph ORC["agent-orchestrator :8002 (LangGraph)"]
            A["1. Audio agent"] --> R["2. Knowledge RAG agent"] --> L["3. Reasoning LLM agent"]
        end

        A -->|POST /predict| AE["audio-engine :8001 (ONNX CNN)"]
        R -->|vector search| Q[("vector-db (Qdrant)")]
        L -->|/api/generate| O["llm-server (Ollama)"]
        AE -.->|inference logs| M[("mlflow :5000")]
    end

    ORC -->|Server-Sent Events| GW
    GW -->|stream| U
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

| What                                                    | Where                                     |
| ------------------------------------------------------- | ----------------------------------------- |
| Fine-tuned LLM weights                                  | `models/cardioagent.gguf`                 |
| Embedding model (run `bash scripts/download_models.sh`) | `models/multilingual-e5-small/`           |
| ESC guideline PDFs (names in `rag_engine/config.py`)    | `rag_engine/docs/`                        |
| Raw datasets (training only)                            | `datasets/physionet/`, `datasets/pascal/` |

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

## The audio engine

**Data:** PhysioNet/CinC 2016 (`training-a` to `training-f`) and the PASCAL heart-sound
challenge (`normal`, plus `extra` and `murmur` labelled abnormal): 3,785 recordings,
2,926 normal and 859 abnormal.

The pipeline is a sequence of scripts in `audio_engine/src/`. They all read
`config.py`, so training and serving use exactly the same parameters:

| Step  | Script                 | What it does                                                                                          |
| ----- | ---------------------- | ----------------------------------------------------------------------------------------------------- |
| 1     | `prepare.py`           | Merges both datasets into `artifacts/manifest.csv` (paths, labels, durations, MD5 to spot duplicates) |
| 2     | `preprocess.py`        | Resample to 2 kHz mono, cut into 5 s windows, standardise each window                                 |
| 3     | `split.py`             | 3-fold split **by recording**, stratified on source × label                                           |
| 4     | `features.py`          | Per window: raw wave, 42 MFCC/ZCR features, 64×157 Mel image                                          |
| 5     | `export_ourdataset.py` | Writes `ourdataset/kfold{1,2,3}/{train 66,test 34}/{normal,abnormal}/`                                |
| 6     | `train/benchmark.py`   | Trains and compares 5 model families over the 3 folds, logs to MLflow                                 |
| 7     | `train/export_onnx.py` | Trains the final CNN, exports it to ONNX, registers it in MLflow                                      |
| serve | `serve.py`, `app.py`   | ONNX Runtime inference behind FastAPI `/predict` and `/health`                                        |

Models compared: Decision Tree and SVM (MFCC features), a custom CNN and a ResNet18
transfer model (Mel images), and a CNN + Transformer (raw waveform). Selection favours
**recording-level recall on the abnormal class**, because missing a pathological heart
is the costly error. At inference, window probabilities are averaged, and the recording
is flagged abnormal when the mean is ≥ `serve.THRESHOLD`.

Training runs on Colab, Kaggle or a local GPU:

```bash
cd audio_engine
pip install -r requirements.txt -r requirements-train.txt
cd src
python prepare.py && python split.py && python export_ourdataset.py
python -m train.benchmark
python -m train.export_onnx
```

## The knowledge base (RAG)

- **Sources:** the 2024 ESC guidelines on atrial fibrillation, chronic coronary
  syndromes and hypertension, and the 2026 heart-failure guidelines (`rag_engine/config.py`).
- **Chunking** (`chunking.py`): PDF to Markdown with `pymupdf4llm`, split along headings,
  then semantic splitting with a word-count fallback (about 220 words, 40 overlap). Every
  chunk keeps its page numbers and a section breadcrumb.
- **Embeddings:** `intfloat/multilingual-e5-small` (384 dimensions, cosine), with the e5
  `passage:` and `query:` prefixes, loaded from a local copy with Hugging Face offline mode on.
- **Store:** Qdrant collection `esc_guidelines` (1,415 chunks).
- **Evaluation:** `python -m rag_engine.evaluate` reports Hit@1/3/5 and MRR on
  `eval_questions.json`.

## The agents

The orchestrator is a three-node LangGraph (`agents/graph.py`). If the audio step fails,
the graph stops and streams the error. The reasoning step:

- restricts the model to the numbered excerpts and asks for JSON matching `CardioReport`,
- passes that schema to Ollama's `format` option, so generation is constrained to it,
- validates the answer with Pydantic and rejects citations outside the retrieved excerpts,
- retries once with the error message, then returns a safe `inconclusive` fallback.

The LLM is a fine-tuned model exported to GGUF and served by Ollama as `cardio-llm`
(`models/Modelfile`: temperature 0.2, 4,096-token context).

## Guardrails

`api/guardrails.py` runs before anything reaches a model:

- **File:** size limit (25 MB), `.wav` extension, audio content type.
- **WAV header**, parsed by hand: PCM or float only, 8/16/24/32-bit, mono or stereo,
  2 to 48 kHz, 1 to 120 s, and silent recordings are rejected.
- **Question:** Unicode-normalised, control characters removed, 500-character limit;
  rejects model template tokens, text imitating the internal prompt sections, and common
  prompt-injection phrases in English and French.

## MLOps: tracking and model registry

The `mlflow` service stores:

- `cardio-audio-benchmark`: the 5-model benchmark, imported from Colab
  (`scripts/import_colab_mlflow.py` with `experiments/colab-results.zip`);
- the `cardio-model` entry in the model registry, from `export_onnx.py`;
- `cardio-inference`: one run per `/predict` call with label, scores, latency and model
  version. Only a SHA-256 of the audio is logged, never the audio or its filename, and
  logging happens after the response, so it never slows a prediction down.

## Results

Recording-level scores on the abnormal class, mean over 3 folds, decision threshold 0.5
(source: `benchmark_summary.json` in `experiments/colab-results.zip`):

| Model                           | Recall | Precision |    F1 | Accuracy |
| ------------------------------- | -----: | --------: | ----: | -------: |
| Decision Tree                   |  76.7% |     62.0% | 68.6% |    84.1% |
| SVM                             |  70.2% |     73.5% | 71.8% |    87.5% |
| ResNet18 transfer               |  76.0% |     74.0% | 74.5% |    88.2% |
| CNN + Transformer               |  72.9% |     66.6% | 69.0% |    85.1% |
| Custom CNN, baseline            |  93.2% |     52.9% | 67.3% |    79.3% |
| Custom CNN, LR 5e-4             |  91.2% |     56.8% | 70.0% |    82.3% |
| Custom CNN, LR 1e-4             |  89.5% |     56.2% | 69.1% |    81.9% |
| Custom CNN, batch 16            |  88.3% |     59.0% | 70.5% |    83.2% |
| Custom CNN, batch 64            |  80.8% |     62.6% | 70.5% |    84.7% |
| Custom CNN, 20 epochs           |  88.5% |     61.0% | 71.7% |    84.1% |
| Custom CNN, abnormal weight 1.5 |  95.9% |     50.6% | 66.1% |    77.7% |

The custom CNN was chosen because it misses the fewest abnormal recordings. The cost is
more false alarms, which is acceptable for a screening aid that always defers to a clinician.

## Testing and CI

The tests run inside the orchestrator image, so nothing large is downloaded:

```bash
docker compose run --rm --no-deps -v "$PWD":/work:z -w /work agent-orchestrator \
  sh -c "pip install -q pytest pytest-asyncio && python -m pytest -q tests/test_rag.py tests/test_agents.py"
```

| File                       | Covers                                                         |
| -------------------------- | -------------------------------------------------------------- |
| `tests/test_guardrails.py` | WAV parsing and every upload / question rejection              |
| `tests/test_agents.py`     | report validation and the three nodes (HTTP and Qdrant mocked) |
| `tests/test_rag.py`        | retrieval and query building (Qdrant and embeddings mocked)    |
| `tests/test_audio*.py`     | preprocessing, features, ONNX inference and the `/predict` API |

GitHub Actions (`.github/workflows/ci.yml`) compiles all Python sources, runs the
guardrail tests, and builds the orchestrator image on every push and pull request.

## Configuration

| Variable                                  | Service           | Default                          | Meaning                               |
| ----------------------------------------- | ----------------- | -------------------------------- | ------------------------------------- |
| `AGENT_ORCHESTRATOR_URL`                  | api-gateway       | `http://agent-orchestrator:8002` | Where requests are forwarded          |
| `MAX_UPLOAD_MB`                           | api-gateway       | `25`                             | Upload size limit                     |
| `MIN_DURATION_SEC` / `MAX_DURATION_SEC`   | api-gateway       | `1` / `120`                      | Accepted recording length             |
| `MAX_PROMPT_CHARS`                        | api-gateway       | `500`                            | Question length limit                 |
| `AUDIO_ENGINE_URL`                        | orchestrator      | `http://localhost:8001`          | Audio engine                          |
| `VECTOR_DB_URL`                           | orchestrator, rag | `http://localhost:6333`          | Qdrant                                |
| `LLM_SERVER_URL`                          | orchestrator      | `http://localhost:11434`         | Ollama                                |
| `LLM_MODEL`                               | orchestrator      | `cardio-llm`                     | Ollama model name                     |
| `MOCK_LLM`                                | orchestrator      | `false`                          | Canned report instead of the LLM      |
| `LLM_NUM_PREDICT` / `LLM_TIMEOUT_SECONDS` | orchestrator      | `512` / `180`                    | Generation limits                     |
| `EMBED_MODEL`                             | orchestrator, rag | `intfloat/multilingual-e5-small` | Embedding model name or folder        |
| `CARDIO_MODEL_PATH`                       | audio-engine      | `<artifacts>/cardio_model.onnx`  | Served model                          |
| `CARDIO_TRACK_INFERENCE`                  | audio-engine      | `1`                              | `0` disables MLflow inference logging |
| `GROQ_API_KEY`                            | rag (synthesizer) | none                             | Only to generate evaluation questions |

## Known limitations

- **Decision threshold.** The benchmark was scored at 0.5, but the served model uses
  `serve.THRESHOLD = 0.55`, which lowers abnormal recall compared with the table above.
  Borderline recordings (scores near the threshold) are still reported as a firm label.
- **Report consistency.** The JSON schema checks structure, not meaning: the LLM can
  still produce recommendations that contradict each other.
- **Dependencies.** Only the gateway and MLflow have pinned versions.
- **Validation.** Folds are split by recording. PASCAL recordings from the same
  session (for example `101_1305030823364_B` and `..._E`) can end up on both sides
  of a split, so PASCAL scores are likely optimistic. Grouping by session is planned.
