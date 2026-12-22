"""Tests for rag_engine/retriever.py (Qdrant and the embedding model are mocked)."""
from types import SimpleNamespace

import numpy as np

from rag_engine import config, retriever



def test_retrieve_returns_validated_chunks(monkeypatch):
    query = "heart sounds and cardiac auscultation"

    class FakeEmbeddingModel:
        def encode(self, text, normalize_embeddings):
            assert normalize_embeddings is True
            assert text == config.QUERY_PREFIX + query
            return np.array([0.1, 0.2, 0.3])

    payload = {
        "text": "First and second heart sounds are assessed.",
        "doc_id": "guideline-document",
        "title": "ESC Guidelines",
        "page_start": 12,
        "page_end": 13,
        "doc_type": "guideline",
        "chunk_id": "chunk-001",
    }

    class FakeQdrantClient:
        def query_points(self, **kwargs):
            assert kwargs["collection_name"] == config.COLLECTION
            assert kwargs["limit"] == config.TOP_K
            assert kwargs["score_threshold"] == (config.SCORE_THRESHOLD or None)
            assert kwargs["query"] == [0.1, 0.2, 0.3]

            point = SimpleNamespace(
                score=0.85,
                payload=payload,
            )

            return SimpleNamespace(points=[point])

    monkeypatch.setattr(
        retriever,
        "_model",
        lambda: FakeEmbeddingModel(),
    )

    monkeypatch.setattr(
        retriever,
        "_client",
        lambda: FakeQdrantClient(),
    )

    results = retriever.retrieve(
        query=query,
        top_k=config.TOP_K,
        score_threshold=config.SCORE_THRESHOLD,
        collection=config.COLLECTION,
    )

    assert len(results) == 1
    assert results[0].text == payload["text"]
    assert results[0].title == payload["title"]
    assert results[0].page_start == 12
    assert results[0].score == 0.85


def test_retrieve_returns_empty_list_when_no_results(monkeypatch):
    class FakeEmbeddingModel:
        def encode(self, *args, **kwargs):
            return np.array([0.1, 0.2, 0.3])

    class FakeQdrantClient:
        def query_points(self, **kwargs):
            return SimpleNamespace(points=[])

    monkeypatch.setattr(
        retriever,
        "_model",
        lambda: FakeEmbeddingModel(),
    )

    monkeypatch.setattr(
        retriever,
        "_client",
        lambda: FakeQdrantClient(),
    )

    results = retriever.retrieve(
        query="heart sounds",
        top_k=config.TOP_K,
        score_threshold=config.SCORE_THRESHOLD,
        collection=config.COLLECTION,
    )

    assert results == []


# ---------------------------------------------------------
# Query construction
# ---------------------------------------------------------

def test_build_query_includes_user_prompt():
    query = retriever.build_query(
        "abnormal",
        "dyspnea",
    )

    assert "dyspnea" in query
    assert "abnormal" in query.lower()


def test_build_query_handles_normal_audio():
    query = retriever.build_query("normal")

    assert "normal" in query.lower()
    assert "heart sounds" in query.lower()
