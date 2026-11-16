# agents/nodes.py
import json, time, httpx
from pydantic import ValidationError
from langgraph.types import StreamWriter
from agents import config
from agents.schemas import State, CardioReport
from agents.prompts import build_prompt

# ---------- Node 1: AudioAgent ----------
async def audio_agent(state: State):
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(f"{config.AUDIO_URL}/predict",
                files={"file": ("pcg.wav", state["wav_bytes"], "audio/wav")})
            r.raise_for_status()
        return {"audio_result": r.json()}
    except Exception as e:
        return {"error": f"audio-engine failed: {e}"}

# ---------- Node 2: KnowledgeRAGAgent ----------
_embedder = _qdrant = None

def _load():
    global _embedder, _qdrant
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        from qdrant_client import QdrantClient
        _embedder = SentenceTransformer(config.EMBED_MODEL)
        _qdrant = QdrantClient(url=config.VECTOR_URL)

def build_query(audio: dict, user_prompt: str | None) -> str:
    if audio["label"] == "abnormal":
        q = "abnormal heart sound murmur diagnostic work-up and management recommendations"
    else:
        q = "normal heart sounds follow-up and when to refer"
    return f"{q}. {user_prompt}" if user_prompt else q

async def knowledge_rag_agent(state: State):
    if state.get("error"):
        return {}
    try:
        _load()
        query = build_query(state["audio_result"], state.get("user_prompt"))
        hits = _qdrant.query_points(
            collection_name=config.COLLECTION,
            query=_embedder.encode(query).tolist(),
            limit=config.TOP_K).points
        chunks = [{"text": h.payload["text"], "source": h.payload["source"],
                   "page": h.payload["page"], "score": h.score}
                  for h in hits if h.score >= config.MIN_SCORE]
        return {"retrieved_chunks": chunks}
    except Exception:
        return {"retrieved_chunks": []}      # degrade gracefully: LLM will say "no guideline"

# ---------- Node 3: ReasoningLLMAgent ----------
async def _call_llm(prompt: str, writer=None) -> str:
    parts = []
    payload = {"model": config.LLM_MODEL, "prompt": prompt, "stream": True,
               "format": "json", "options": {"temperature": 0.2}}
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", f"{config.LLM_URL}/api/generate", json=payload) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line:
                    continue
                token = json.loads(line).get("response", "")
                if token:
                    parts.append(token)
                    if writer:
                        writer({"token": token})
    return "".join(parts)

def _validate(raw: str, n_chunks: int) -> CardioReport:
    report = CardioReport.model_validate_json(raw)
    bad = [i for i in report.cited_sources if not 1 <= i <= n_chunks]
    if bad:
        raise ValueError(f"cited sources not in retrieved chunks: {bad}")
    return report

FALLBACK = {"audio_finding": "inconclusive", "confidence": 0.0,
            "summary": "The analysis could not be validated. Please consult a clinician.",
            "recommendations": [], "cited_sources": [],
            "limitations": "Decision support only, not a diagnosis."}

async def reasoning_llm_agent(state: State, writer: StreamWriter):
    if state.get("error"):
        return {}
    chunks = state.get("retrieved_chunks", [])
    prompt = build_prompt(state["audio_result"], chunks, state.get("user_prompt"))

    raw = await _call_llm(prompt, writer)                  # attempt 1 (streamed to user)
    try:
        report = _validate(raw, len(chunks))
    except (ValidationError, ValueError) as e:
        retry_prompt = prompt + f"\n\nYour previous answer was invalid ({e}). Return valid JSON only."
        raw = await _call_llm(retry_prompt, writer=None)   # attempt 2 (not streamed)
        try:
            report = _validate(raw, len(chunks))
        except (ValidationError, ValueError):
            return {"raw_llm_output": raw, "final_report": FALLBACK,
                    "error": "validation failed twice"}
    return {"raw_llm_output": raw, "final_report": report.model_dump()}