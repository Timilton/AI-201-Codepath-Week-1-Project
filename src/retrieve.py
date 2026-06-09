"""Milestone 4 (stage 4) — retrieval.

`retrieve(query, k)` embeds a question with the SAME model used to build the
index, runs a cosine similarity search over the ChromaDB collection, and returns
the top-k chunks with their source attribution and distance score.

Run as a script to test retrieval against the Evaluation Plan queries in
planning.md — it prints each returned chunk and its distance so you can judge
relevance:

    .venv/bin/python src/retrieve.py
    .venv/bin/python src/retrieve.py "your own question here" --k 5
"""

from __future__ import annotations

import argparse
import textwrap
from dataclasses import dataclass

from vector_store import embed, get_collection

# Top-k from planning.md's Retrieval Approach. Start at 4: enough to surface the
# relevant chunk(s) without diluting context with loosely-related material.
DEFAULT_K = 4


@dataclass
class RetrievedChunk:
    text: str
    source: str        # which document it came from (for attribution)
    chunk_index: int   # its position within that document
    distance: float    # cosine distance; lower = more similar (0 ≈ identical)


def retrieve(query: str, k: int = DEFAULT_K) -> list[RetrievedChunk]:
    """Return the k chunks most semantically similar to `query`.

    The query is embedded with the same all-MiniLM-L6-v2 model and cosine space
    the index was built with, so query and chunk vectors live in the same space
    and their distances are comparable.
    """
    collection = get_collection(create=False)

    # query_embeddings expects a LIST of query vectors; we pass one and read
    # results[...][0]. include= asks Chroma to return the chunk text and
    # metadata alongside the default ids; distances come back by default.
    results = collection.query(
        query_embeddings=embed([query]),
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    # Each value in `results` is a list-of-lists, one inner list per query. With
    # a single query we take index [0] of each and zip them back together.
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    return [
        RetrievedChunk(
            text=doc,
            source=meta.get("source", "?"),
            chunk_index=meta.get("chunk_index", -1),
            distance=dist,
        )
        for doc, meta, dist in zip(documents, metadatas, distances)
    ]


# --------------------------------------------------------------------------- #
# Test harness — 3+ Evaluation Plan queries (planning.md)
# --------------------------------------------------------------------------- #
# Three of the five evaluation questions, enough to sanity-check retrieval per
# the milestone instructions. Q5 (the intentional aggregation failure case) is
# left for the generation milestone.
EVAL_QUERIES = [
    "What are the best Michelin-starred restaurants to eat at in D.C.?",
    "Which restaurants are recommended for Italian food in D.C.?",
    "What's a good D.C. restaurant for a special occasion or date night, and why?",
]


def _print_results(query: str, k: int) -> None:
    print("=" * 78)
    print(f"QUERY: {query}")
    print("=" * 78)
    for rank, c in enumerate(retrieve(query, k), start=1):
        # A distance above ~0.6-0.7 flags a weak match worth inspecting.
        flag = "  <-- weak match (>0.6)" if c.distance > 0.6 else ""
        print(f"\n[{rank}] distance={c.distance:.3f}  "
              f"source={c.source}  chunk #{c.chunk_index}{flag}")
        print(textwrap.fill(c.text, width=76,
                            initial_indent="    ", subsequent_indent="    "))
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("query", nargs="?", help="a single query to test")
    ap.add_argument("--k", type=int, default=DEFAULT_K, help="how many chunks")
    args = ap.parse_args()

    queries = [args.query] if args.query else EVAL_QUERIES
    for q in queries:
        _print_results(q, args.k)


if __name__ == "__main__":
    main()
