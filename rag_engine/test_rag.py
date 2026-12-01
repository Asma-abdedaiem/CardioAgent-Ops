import pytest
from qdrant_client import QdrantClient

from rag_engine import config
from rag_engine.chunking import clean_text, split_words


def test_clean_text_removes_page_numbers_and_joins_hyphens():
    out = clean_text("12\nauriculo-\nventriculaire\nsuite")
    assert "12" not in out
    assert "auriculoventriculaire suite" in out


def test_clean_text_cut_after():
    assert "ref" not in clean_text("corps REFERENCES ref", cut_after="REFERENCES")


def test_split_words_overlap_and_coverage():
    text = " ".join(str(i) for i in range(100))
    chunks = split_words(text, size=30, overlap=10)
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    assert chunks[-1].split()[-1] == "99"


def _qdrant_up() -> bool:
    try:
        QdrantClient(url=config.QDRANT_URL, timeout=2).get_collections()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _qdrant_up(), reason="vector-db not running")
def test_retrieve_returns_cited_chunks():
    from rag_engine.retriever import retrieve
    hits = retrieve("durée du premier bruit B1")
    assert hits and hits[0].page >= 1 and hits[0].source