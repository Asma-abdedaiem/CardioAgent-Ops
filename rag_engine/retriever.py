import time
from functools import lru_cache

from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from sentence_transformers import SentenceTransformer

from rag_engine import config


class RetrievedChunk(BaseModel):
    text: str
    doc_id: str
    title: str
    page_start: int
    page_end: int
    score: float
    doc_type: str
    chunk_id: str


@lru_cache(maxsize=1) #Load the embedding model only once
def _model() -> SentenceTransformer:
    return SentenceTransformer(config.EMBED_MODEL)


@lru_cache(maxsize=1) #Create the Qdrant client only once
def _client() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL, timeout=30) 


def retrieve(
    query: str,
    top_k: int = config.TOP_K,
    score_threshold: float = config.SCORE_THRESHOLD,
    collection: str = config.COLLECTION,
    retries: int = 5,
) -> list[RetrievedChunk]:
    vec = _model().encode(config.QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    for attempt in range(retries):
        try:
            hits = _client().query_points(
                collection_name=collection,
                query=vec,
                limit=top_k,
                score_threshold=score_threshold or None,
            ).points
            return [RetrievedChunk(score=h.score, **h.payload) for h in hits]
        except (ResponseHandlingException, ConnectionError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)   # vector-db may still be starting
    return []


# INTEGRATION-POINT (1/3): called by KnowledgeRAGAgent.
# Replace with the real AudioAgent output schema when linking.
def build_query(audio_label: str, user_prompt: str | None = None) -> str:
    if audio_label.lower() == "normal":
        base = "normal heart sounds S1 S2 cardiac auscultation"
    else:
        base = "abnormal heart sounds heart murmurs cardiac auscultation"

    if user_prompt:
        base += " " + user_prompt

    return base


# INTEGRATION-POINT (2/3): this string goes into LangGraph's shared state
# (state["rag_context"]) and is read by ReasoningLLM-Agent.
def format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{c.source}, p.{c.page}]\n{c.text}" for c in chunks)