
from types import SimpleNamespace

import pytest

from rag_engine import config, retriever
from rag_engine.chunking import clean_text, split_words


# ---------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------

def test_clean_text_removes_page_numbers_and_joins_hyphens():
    out = clean_text("12\nauriculo-\nventriculaire\nsuite")

    assert "12" not in out
    assert "auriculoventriculaire suite" in out


def test_clean_text_cut_after():
    out = clean_text(
        "corps REFERENCES ref",
        cut_after="REFERENCES",
    )

    assert "ref" not in out


# ---------------------------------------------------------
# Chunk splitting
# ---------------------------------------------------------

def test_split_words_overlap_and_coverage():
    text = " ".join(str(i) for i in range(100))

    chunks = split_words(text, size=30, overlap=10)

    assert chunks
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    assert chunks[-1].split()[-1] == "99"


def test_split_words_preserves_all_content():
    text = " ".join(str(i) for i in range(100))

    chunks = split_words(text, size=30, overlap=10)
    reconstructed_words = set()

    for chunk in chunks:
        reconstructed_words.update(chunk.split())

    assert reconstructed_words == set(text.split())


def test_split_words_returns_single_chunk_for_short_text():
    text = "short medical guideline text"

    chunks = split_words(text, size=30, overlap=10)

    assert len(chunks) == 1
    assert chunks[0] == text


# ---------------------------------------------------------
# Retrieval (Qdrant and embedding model mocked)
# ---------------------------------------------------------

def test_retrieve_returns_validated_chunks(monkeypatch):
    query = "heart sounds and cardiac auscultation"

    class FakeEmbeddingModel:
        def encode(self, text, normalize_embeddings):
            assert normalize_embeddings is True
            assert text == config.QUERY_PREFIX + query
            return [0.1, 0.2, 0.3]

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
            assert kwargs["score_threshold"] == config.SCORE_THRESHOLD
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
            return [0.1, 0.2, 0.3]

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
