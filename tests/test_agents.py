
import json

import pytest
from pydantic import ValidationError

from agents.schemas import CardioReport
from agents.nodes import (
    _validate,
    audio_agent,
    knowledge_rag_agent,
    reasoning_llm_agent,
    build_rag_query,
)
from agents import config


GOOD = json.dumps({
    "audio_finding": "abnormal",
    "confidence": 0.9,
    "summary": "An abnormal finding requiring further clinical assessment.",
    "recommendations": ["Echo"],
    "cited_sources": [1],
    "limitations": "Decision support only, not a diagnosis.",
})


def test_valid_report_accepted():
    report = _validate(GOOD, n_chunks=2)
    assert report.audio_finding == "abnormal"


def test_confidence_out_of_range_rejected():
    invalid = json.loads(GOOD)
    invalid["confidence"] = 1.7

    with pytest.raises(ValidationError):
        CardioReport.model_validate(invalid)


def test_citation_outside_chunks_rejected():
    with pytest.raises(ValueError):
        _validate(GOOD, n_chunks=0)


def test_malformed_json_rejected():
    with pytest.raises(ValidationError):
        _validate("not json", n_chunks=2)


def test_query_includes_user_context():
    query = build_rag_query("abnormal", "dyspnea")
    assert "dyspnea" in query


@pytest.mark.asyncio
async def test_audio_agent_returns_prediction(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"label": "normal", "confidence": 0.95}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            return FakeResponse()

    monkeypatch.setattr("agents.nodes.httpx.AsyncClient", FakeClient)

    result = await audio_agent({"wav_bytes": b"fake wav"})

    assert result["audio_result"]["label"] == "normal"
    assert result["audio_result"]["confidence"] == 0.95


@pytest.mark.asyncio
async def test_audio_agent_handles_request_failure(monkeypatch):
    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            raise RuntimeError("connection failed")

    monkeypatch.setattr("agents.nodes.httpx.AsyncClient", FakeClient)

    result = await audio_agent({"wav_bytes": b"fake wav"})

    assert "error" in result
    assert "audio-engine failed" in result["error"]


@pytest.mark.asyncio
async def test_rag_skips_after_audio_error():
    result = await knowledge_rag_agent({"error": "audio failed"})
    assert result == {}


@pytest.mark.asyncio
async def test_rag_returns_retrieved_chunks(monkeypatch):
    class FakeChunk:
        text = "Guideline text"
        title = "ESC Guidelines"
        doc_id = "guideline"
        page_start = 12
        score = 0.85

    async def fake_to_thread(func, **kwargs):
        return [FakeChunk()]

    monkeypatch.setattr("agents.nodes.asyncio.to_thread", fake_to_thread)

    result = await knowledge_rag_agent({
        "audio_result": {"label": "abnormal"},
        "user_prompt": "heart murmur",
    })

    assert len(result["retrieved_chunks"]) == 1
    assert result["retrieved_chunks"][0]["text"] == "Guideline text"
    assert result["retrieved_chunks"][0]["source"] == "ESC Guidelines"
    assert result["retrieved_chunks"][0]["page"] == 12


@pytest.mark.asyncio
async def test_mock_reasoning_returns_valid_report(monkeypatch):
    monkeypatch.setattr(config, "MOCK_LLM", True)

    result = await reasoning_llm_agent({
        "audio_result": {
            "label": "abnormal",
            "confidence": 0.9,
        },
        "retrieved_chunks": [],
    })

    report = CardioReport.model_validate(result["final_report"])

    assert report.audio_finding == "abnormal"
    assert report.confidence == 0.9
    assert result["raw_llm_output"]


@pytest.mark.asyncio
async def test_reasoning_skips_after_error():
    result = await reasoning_llm_agent({"error": "previous node failed"})
    assert result == {}
