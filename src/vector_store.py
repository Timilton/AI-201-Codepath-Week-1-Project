"""Milestone 4 — shared embedding + vector-store configuration.

This module is the single source of truth for the embedding model, the ChromaDB
location, and the collection so that `embed_index.py` (which writes the index)
and `retrieve.py` (which reads it) can never drift apart — they MUST embed
queries with the same model and read the same collection they were written with.

Architecture (planning.md, stages 3-4):

    chunk text --[all-MiniLM-L6-v2]--> 384-dim vector
                                          |
                                          v
                        ChromaDB collection (cosine space)
                        stored with {source, chunk_index}
                                          |
    query text --[same model]--> vector --+--> top-k nearest chunks

Why cosine distance: all-MiniLM-L6-v2 produces embeddings meant to be compared
by cosine similarity, so we tell Chroma to use the cosine space (`hnsw:space`).
That makes the distances Chroma returns land in roughly 0 (identical meaning) to
1 (unrelated) — the same scale the assignment's "0.18 good / 0.61 bad" examples
use. Chroma's default is squared-L2, whose numbers wouldn't match that scale.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
MODEL_NAME = "all-MiniLM-L6-v2"          # local, no API key, 384-dim output
COLLECTION_NAME = "dc_dining"

ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = ROOT / "chroma_db"          # on-disk, persists between runs
CHUNKS_PATH = ROOT / "documents" / "chunks.jsonl"


# --------------------------------------------------------------------------- #
# Model + client (cached so repeated calls in one process are cheap)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def get_model():
    """Load the sentence-transformers model once per process.

    The first call downloads ~80 MB of weights to the HuggingFace cache; every
    later call in the same process returns the already-loaded model.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=1)
def get_client():
    """A PersistentClient writes the index to CHROMA_DIR so it survives between
    runs — embed once with `embed_index.py`, then query as many times as you
    like without re-embedding."""
    import chromadb

    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection(create: bool = False):
    """Return the dc_dining collection.

    create=True  -> used by the indexer; makes the collection if missing.
    create=False -> used by retrieval; raises a clear error if you query before
                    you've built the index.
    """
    client = get_client()
    if create:
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except Exception as exc:  # noqa: BLE001 - turn Chroma's error into a hint
        raise SystemExit(
            f"Collection '{COLLECTION_NAME}' not found in {CHROMA_DIR}. "
            "Build the index first:  .venv/bin/python src/embed_index.py"
        ) from exc


def embed(texts: list[str]):
    """Embed a list of strings into a list of 384-float vectors.

    normalize_embeddings=True returns unit vectors. Combined with the cosine
    space above this keeps distances numerically well-behaved and on the
    expected 0-to-1 scale.
    """
    model = get_model()
    return model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()
