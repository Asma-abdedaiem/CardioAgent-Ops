
# agents/nodes.py
#
# LangGraph nodes for the CardioAgent-Ops orchestration pipeline.
#
# Pipeline:
#   1. audio_agent          -> Sends the WAV file to the Audio Engine.
#   2. knowledge_rag_agent  -> Retrieves relevant ESC guideline chunks.
#   3. reasoning_llm_agent  -> Generates and validates the final report.
#
# Note:
#   MOCK_LLM=true generates a simulated report for integration testing.
#   It is NOT a real clinical interpretation.

import asyncio
import json
import logging
import time

import httpx
from pydantic import ValidationError

from agents import config
from agents.schemas import State, CardioReport
from agents.prompts import build_prompt
from rag_engine.retriever import (
    build_query as build_rag_query,
    retrieve,
)


# ---------------------------------------------------------
# Logging
# ---------------------------------------------------------

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# NODE 1: Audio Agent
# ---------------------------------------------------------
#
# Responsibilities:
#   - Receive the uploaded WAV bytes from the graph state.
#   - Send the audio file to the Audio Engine.
#   - Store the prediction in the graph state.
#
# Expected Audio Engine response:
#   {
#       "label": "normal",
#       "confidence": 0.95,
#       "p_abnormal": 0.05,
#       ...
#   }

async def audio_agent(state: State):

    try:
        logger.info("Audio: sending WAV file to Audio Engine")

        async with httpx.AsyncClient(timeout=60) as client:

            response = await client.post(
                f"{config.AUDIO_URL}/predict",
                files={
                    "file": (
                        "pcg.wav",
                        state["wav_bytes"],
                        "audio/wav",
                    )
                },
            )

            # Raise an exception if the Audio Engine returns an HTTP error.
            response.raise_for_status()

        # Convert the JSON response into a Python dictionary.
        audio_result = response.json()

        logger.info(
            "Audio: prediction completed - label=%s, confidence=%s",
            audio_result.get("label"),
            audio_result.get("confidence"),
        )

        # LangGraph merges this dictionary into the graph state.
        return {
            "audio_result": audio_result
        }

    except Exception as e:

        logger.exception("Audio: Audio Engine request failed")

        return {
            "error": f"audio-engine failed: {e}"
        }


# ---------------------------------------------------------
# NODE 2: Knowledge RAG Agent
# ---------------------------------------------------------
#
# Responsibilities:
#   - Build a search query using the audio prediction.
#   - Include the user's question when provided.
#   - Generate an embedding using the configured embedding model.
#   - Search the Qdrant ESC guidelines collection.
#   - Return the retrieved chunks to the graph state.
#
# asyncio.to_thread() runs the synchronous retrieval function
# in a worker thread so it does not block the async event loop.

async def knowledge_rag_agent(state: State):

    # Do not run RAG if the Audio Engine failed.
    if state.get("error"):

        logger.error(
            "RAG: skipped because the audio node failed: %s",
            state["error"],
        )

        return {}

    start = time.monotonic()

    logger.info("RAG: node started")

    try:

        # Build a query based on the predicted audio label.
        # The user's prompt is appended when available.
        query = build_rag_query(
            state["audio_result"]["label"],
            state.get("user_prompt"),
        )

        logger.info("RAG: query built: %s", query)

        # Retrieve relevant chunks from Qdrant.
        logger.info("RAG: starting embedding and Qdrant retrieval")

        retrieved = await asyncio.to_thread(
            retrieve,
            query=query,
            top_k=config.TOP_K,
            score_threshold=config.MIN_SCORE,
            collection=config.COLLECTION,
        )

        logger.info(
            "RAG: retrieval completed, %d chunks in %.2f seconds",
            len(retrieved),
            time.monotonic() - start,
        )

        # Convert Pydantic RetrievedChunk objects into dictionaries.
        # These dictionaries are stored in the LangGraph state.
        chunks = [
            {
                "text": chunk.text,
                "source": chunk.title or chunk.doc_id,
                "page": chunk.page_start,
                "score": chunk.score,
            }
            for chunk in retrieved
        ]

        # Display retrieved chunks during integration testing.
        print("\n========== RAG RETRIEVAL ==========", flush=True)
        print(f"Retrieved {len(chunks)} chunks", flush=True)

        for i, chunk in enumerate(chunks, 1):
            print(f"\n--- Chunk {i} ---", flush=True)
            print(f"Source: {chunk['source']}", flush=True)
            print(f"Page: {chunk['page']}", flush=True)
            print(f"Score: {chunk['score']:.4f}", flush=True)
            print(f"Text: {chunk['text'][:300]}", flush=True)

        print("===================================\n", flush=True)

        return {
            "retrieved_chunks": chunks
        }

    except Exception:

        # Log the complete exception and let it propagate.
        # This makes RAG failures visible in the orchestrator traceback.
        logger.exception(
            "RAG: node failed after %.2f seconds",
            time.monotonic() - start,
        )

        raise


# ---------------------------------------------------------
# LLM HELPER: Call Ollama
# ---------------------------------------------------------
#
# Responsibilities:
#   - Send a prompt to the Ollama API.
#   - Read its streamed JSON response.
#   - Concatenate generated text into one string.
#
# This helper does not use LangGraph's StreamWriter.
# That avoids the runnable-context issue encountered earlier.

async def _call_llm(prompt: str) -> str:
    parts = []

    payload = {
        "model": config.LLM_MODEL,
        "prompt": prompt,
        "stream": True,
        "format": CardioReport.model_json_schema(),
        "options": {
            "temperature": 0.2,
            "num_predict": config.LLM_NUM_PREDICT,
        },
    }

    async with httpx.AsyncClient(
        timeout=config.LLM_TIMEOUT_SECONDS
    ) as client:

        async with client.stream(
            "POST",
            f"{config.LLM_URL}/api/generate",
            json=payload,
        ) as response:

            response.raise_for_status()

            async for line in response.aiter_lines():
                if not line:
                    continue

                data = json.loads(line)

                token = data.get("response", "")
                if token:
                    parts.append(token)

                if data.get("done"):
                    break

    return "".join(parts)

# ---------------------------------------------------------
# LLM HELPER: Validate the generated report
# ---------------------------------------------------------
#
# Responsibilities:
#   - Validate the JSON response against the CardioReport schema.
#   - Verify that cited source indexes refer to retrieved chunks.
#
# Source numbering starts at 1, not 0.

def _validate(raw: str, n_chunks: int) -> CardioReport:

    # Validate the structure and field types using Pydantic.
    report = CardioReport.model_validate_json(raw)

    # Reject references to chunks that were not retrieved.
    bad = [
        index
        for index in report.cited_sources
        if not 1 <= index <= n_chunks
    ]

    if bad:

        raise ValueError(
            f"cited sources not in retrieved chunks: {bad}"
        )

    return report


# ---------------------------------------------------------
# FALLBACK REPORT
# ---------------------------------------------------------
#
# Used when the LLM produces invalid output twice.
# This prevents an invalid generated report from being returned
# as if it were successfully validated.

FALLBACK = {
    "audio_finding": "inconclusive",
    "confidence": 0.0,
    "summary": (
        "The analysis could not be validated. "
        "Please consult a clinician."
    ),
    "recommendations": [],
    "cited_sources": [],
    "limitations": "Decision support only, not a diagnosis.",
}


# ---------------------------------------------------------
# NODE 3: Reasoning LLM Agent
# ---------------------------------------------------------
#
# Responsibilities:
#   - Read the audio prediction and retrieved guideline chunks.
#   - Generate a report using Ollama.
#   - Validate the generated report.
#   - Retry once if the output is invalid.
#   - Return the final report to LangGraph.
#
# IMPORTANT:
#   This function intentionally does NOT accept StreamWriter.
#   The previous implementation called writer() from the mock
#   response and triggered:
#       RuntimeError: Called get_config outside of a runnable context
#
#   For now, the report is returned as a complete result.
#   Token streaming can be reintroduced after integration works.

async def reasoning_llm_agent(state: State):

    # Stop if an earlier node reported an error.
    if state.get("error"):

        logger.error(
            "Reasoning: skipped because an earlier node failed"
        )

        return {}

    # Get the chunks retrieved by the RAG node.
    chunks = state.get("retrieved_chunks", [])

    # -----------------------------------------------------
    # MOCK MODE
    # -----------------------------------------------------
    #
    # Used to test the orchestration pipeline without needing
    # a running Ollama server or a fine-tuned LLM.
    #
    # Set MOCK_LLM=true in Docker Compose to enable this mode.

    if config.MOCK_LLM:

        logger.info("Reasoning: MOCK_LLM enabled")

        report = {
            "audio_finding": state["audio_result"]["label"],

            "confidence": state["audio_result"]["confidence"],

            "summary": (
                "This is a temporary mock report used to test "
                "the CardioAgent-Ops orchestration pipeline."
            ),

            "recommendations": [
                "This is a simulated recommendation.",
                "Consult a qualified clinician for medical interpretation.",
            ],

            "cited_sources": [],

            "limitations": (
                "Mock LLM response. Not a real clinical interpretation."
            ),
        }

        # Serialize the report for consistency with the real LLM path.
        raw = json.dumps(report)

        logger.info("Reasoning: mock report generated successfully")

        return {
            "raw_llm_output": raw,
            "final_report": report,
        }

    # -----------------------------------------------------
    # REAL LLM MODE
    # -----------------------------------------------------
    #
    # Build the prompt using:
    #   - Audio Engine prediction.
    #   - Retrieved ESC guideline chunks.
    #   - User's original question.

    logger.info("Reasoning: generating report with Ollama")

    prompt = build_prompt(
        state["audio_result"],
        chunks,
        state.get("user_prompt"),
    )

    # First LLM attempt.
    raw = await _call_llm(prompt)

    try:

        report = _validate(
            raw,
            len(chunks),
        )

    except (ValidationError, ValueError) as e:

        logger.warning(
            "Reasoning: invalid LLM response, retrying once: %s",
            e,
        )

        # Ask the model to correct its previous invalid response.
        retry_prompt = (
            prompt
            + f"\n\nYour previous answer was invalid ({e}). "
            + "Return valid JSON only."
        )

        raw = await _call_llm(retry_prompt)

        try:

            # Validate the second response.
            report = _validate(
                raw,
                len(chunks),
            )

        except (ValidationError, ValueError):

            logger.exception(
                "Reasoning: LLM response validation failed twice"
            )

            return {
                "raw_llm_output": raw,
                "final_report": FALLBACK,
                "error": "validation failed twice",
            }

    logger.info("Reasoning: report generated and validated successfully")

    return {
        "raw_llm_output": raw,
        "final_report": report.model_dump(),
    }
