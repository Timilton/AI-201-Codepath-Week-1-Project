"""Milestone 4 (stage 3) — embed chunks and load them into ChromaDB.

Reads the chunks produced by the ingestion pipeline (documents/chunks.jsonl from
src/build_corpus.py), embeds each chunk's text with all-MiniLM-L6-v2, and stores
the vectors in a persistent ChromaDB collection together with the metadata
retrieval/attribution needs:

    source       -- the document the chunk came from   (e.g. "10_washingtonian")
    chunk_index  -- the chunk's position in that document (0, 1, 2, ...)

Run:  .venv/bin/python src/embed_index.py
      .venv/bin/python src/embed_index.py --reset   # rebuild from scratch
"""

from __future__ import annotations

import argparse
import json

from vector_store import (
    CHUNKS_PATH,
    COLLECTION_NAME,
    MODEL_NAME,
    embed,
    get_client,
    get_collection,
)


def load_chunks() -> list[dict]:
    """Load chunks.jsonl (one JSON record per line) from the ingestion stage."""
    if not CHUNKS_PATH.exists():
        raise SystemExit(
            f"{CHUNKS_PATH} not found. Run the ingestion pipeline first:\n"
            "    .venv/bin/python src/build_corpus.py"
        )
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_index(reset: bool = False, batch_size: int = 64) -> None:
    records = load_chunks()
    print(f"Loaded {len(records)} chunks from {CHUNKS_PATH.name}")

    # A fresh build: drop any existing collection so re-runs don't pile up
    # duplicate vectors. (Re-adding the same id would otherwise just overwrite,
    # but a clean slate is clearer and avoids stale ids if chunks changed.)
    if reset:
        try:
            get_client().delete_collection(COLLECTION_NAME)
            print(f"Reset: deleted existing '{COLLECTION_NAME}' collection")
        except Exception:  # noqa: BLE001 - fine if it didn't exist yet
            pass

    collection = get_collection(create=True)

    # Build the parallel arrays Chroma's add() expects. A stable, unique id per
    # chunk ("<source>_<chunk_index>") lets us re-run idempotently.
    ids = [f"{r['source']}_{r['chunk_id']}" for r in records]
    documents = [r["text"] for r in records]
    metadatas = [
        {"source": r["source"], "chunk_index": r["chunk_id"]} for r in records
    ]

    print(f"Embedding with {MODEL_NAME} and adding to ChromaDB...")
    for start in range(0, len(records), batch_size):
        end = start + batch_size
        # We compute embeddings ourselves and hand them to Chroma (rather than
        # letting Chroma embed) so the model is explicit and identical to the
        # one retrieval uses. embeddings/documents/metadatas/ids stay aligned
        # by index — element i of each describes the same chunk.
        collection.add(
            ids=ids[start:end],
            embeddings=embed(documents[start:end]),
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"  added {min(end, len(records))}/{len(records)}")

    print(
        f"\nDone. Collection '{COLLECTION_NAME}' now holds "
        f"{collection.count()} chunks.\n"
        "Test retrieval with:  .venv/bin/python src/retrieve.py"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--reset",
        action="store_true",
        help="delete and rebuild the collection from scratch",
    )
    args = ap.parse_args()
    build_index(reset=args.reset)


if __name__ == "__main__":
    main()
