
import os
import warnings
import chromadb
from sentence_transformers import SentenceTransformer

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

_embedder = None
_client = None


def get_embedder():
    global _embedder

    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")  # 384 dim

    return _embedder


def get_client():
    global _client

    if _client is None:
        _client = chromadb.Client()

    return _client


def index_video_chunks(chunks: list[dict]):
    client = get_client()
    collection_name = "youtube_video_rag"

    # Delete old collection if it exists so we start fresh
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(name=collection_name)

    if not chunks:
        return collection

    embedder = get_embedder()

    documents = [c["text"] for c in chunks]
    embeddings = embedder.encode(documents).tolist()

    # Save documents with timestamps
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=documents,
        embeddings=embeddings,
        metadatas=[
            {"timestamp": c["timestamp"]}
            for c in chunks
        ],
    )

    return collection


def search_video(
    collection,
    query: str,
    top_k: int = 3
) -> str:

    total = collection.count()

    if total == 0:
        return "No video transcript available."

    k = min(top_k, total)

    embedder = get_embedder()
    query_emb = embedder.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_emb,
        n_results=k
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    # Format each chunk with its timestamp
    matched_segments = []

    for doc, meta in zip(docs, metas):
        ts = meta.get("timestamp", "00:00")
        matched_segments.append(
            f"[Timestamp {ts}]: {doc}"
        )

    return "\n\n".join(matched_segments)
