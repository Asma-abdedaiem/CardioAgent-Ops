from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from rag_engine import config
from rag_engine.chunking import load_all_chunks


def main() -> None:
    chunks = load_all_chunks()
    print(f"{len(chunks)} chunks (CHUNK_WORDS={config.CHUNK_WORDS})")

    model = SentenceTransformer(config.EMBED_MODEL)  #loads the embedding model
    assert model.get_sentence_embedding_dimension() == config.EMBED_DIM #checks that the model produces vectors of the expected dimension
    #converting every chunk into a vector :
    vectors = model.encode(
        [config.PASSAGE_PREFIX + c["text"] for c in chunks],
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=True,
    ) 

    client = QdrantClient(url=config.QDRANT_URL)
    if client.collection_exists(config.COLLECTION):
        client.delete_collection(config.COLLECTION)   # re-running = clean re-index
    client.create_collection(
        collection_name=config.COLLECTION,
        vectors_config=VectorParams(size=config.EMBED_DIM, distance=Distance.COSINE),
    )
    client.upsert(
        collection_name=config.COLLECTION,
        points=[
            PointStruct(id=i, vector=v.tolist(), payload=c)
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ],
    )
    print("Indexed:", client.count(config.COLLECTION).count, "points")


if __name__ == "__main__":
    main()