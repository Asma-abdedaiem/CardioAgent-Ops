# agents/nodes.py
import asyncio  # ADDED: runs the blocking local retriever without blocking the event loop.
import json, time, httpx
from pydantic import ValidationError
from langgraph.types import StreamWriter
from agents import config
from agents.schemas import State, CardioReport
from agents.prompts import build_prompt
from rag_engine.retriever import build_query as build_rag_query, retrieve  # ADDED: performs RAG retrieval inside the orchestrator.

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
# CHANGED: embedding-model loading and Qdrant access now happen in this orchestrator.

async def knowledge_rag_agent(state: State):
    if state.get("error"):
        return {}
    try:
        query = build_rag_query(state["audio_result"]["label"], state.get("user_prompt"))  # CHANGED: uses the shared RAG query builder.
        retrieved = await asyncio.to_thread(  # ADDED: moves synchronous embedding and Qdrant work off the event loop.
            retrieve,  # ADDED: calls the local retriever imported from rag_engine.
            query=query,  # ADDED: sends the constructed clinical query.
            top_k=config.TOP_K,  # ADDED: preserves the orchestrator result limit.
            score_threshold=config.MIN_SCORE,  # ADDED: preserves the orchestrator similarity threshold.
            collection=config.COLLECTION,  # ADDED: searches the configured Qdrant collection.
        )  # ADDED: completes the background retrieval call.
        chunks = [{  # ADDED: converts RetrievedChunk models to the prompt's existing chunk schema.
            "text": chunk.text,  # ADDED: preserves retrieved guideline text.
            "source": chunk.title or chunk.doc_id,  # ADDED: maps RAG document metadata to the prompt schema.
            "page": chunk.page_start,  # ADDED: maps RAG page metadata to the prompt schema.
            "score": chunk.score,  # ADDED: preserves similarity score.
        } for chunk in retrieved]  # ADDED: normalizes every retrieved chunk.
        return {"retrieved_chunks": chunks}
    except Exception:  # CHANGED: includes local embedding and Qdrant errors.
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

    # TEMPORARY MOCK MODE: bypass Ollama.
    if config.MOCK_LLM:
        report = {
            "audio_finding": state["audio_result"]["label"],
            "confidence": state["audio_result"]["confidence"],
            "summary": (
                "This is a temporary mock report used to test "
                "the CardioAgent-Ops orchestration pipeline."
            ),
            "recommendations": [
                "This is a simulated recommendation.",
                "Consult a qualified clinician for medical interpretation."
            ],
            "cited_sources": [],
            "limitations": (
                "Mock LLM response. Not a real clinical interpretation."
            )
        }

        raw = json.dumps(report)

        for token in [raw[i:i+20] for i in range(0, len(raw), 20)]:
            if writer:
                writer({"token": token})

        return {
            "raw_llm_output": raw,
            "final_report": report
        }

    # REAL LLM MODE
    prompt = build_prompt(
        state["audio_result"],
        chunks,
        state.get("user_prompt")
    )

    raw = await _call_llm(prompt, writer)

    try:
        report = _validate(raw, len(chunks))
    except (ValidationError, ValueError) as e:
        retry_prompt = (
            prompt
            + f"\n\nYour previous answer was invalid ({e}). "
            "Return valid JSON only."
        )

        raw = await _call_llm(retry_prompt, writer=None)

        try:
            report = _validate(raw, len(chunks))
        except (ValidationError, ValueError):
            return {
                "raw_llm_output": raw,
                "final_report": FALLBACK,
                "error": "validation failed twice"
            }

    return {
        "raw_llm_output": raw,
        "final_report": report.model_dump()
    }

