"""Milestone 5 (stage 5) — grounded generation.

`ask(question)` ties the pipeline together: retrieve top-k chunks, build a
prompt that forces the LLM to answer FROM THOSE CHUNKS ONLY, call Groq, and
return the answer alongside the source documents.

Two grounding guarantees, by design:

  1. The SYSTEM PROMPT *enforces* (not suggests) context-only answering: the
     model is told to use only the numbered context, to refuse with a fixed
     sentence when the context is insufficient, and to cite the [source] tags
     that are attached to every context block.

  2. Source attribution is computed IN CODE from the chunks we actually
     retrieved (`result["sources"]`) — it does not depend on the model
     remembering to cite. Even if the LLM forgets, the caller still gets the
     true list of documents the answer was grounded in. The model is *also*
     asked to cite inline so the prose is traceable, but the authoritative
     source list is the programmatic one.

Run:  .venv/bin/python src/generate.py            # end-to-end test queries
      .venv/bin/python src/generate.py "your question here"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from retrieve import DEFAULT_K, RetrievedChunk, retrieve

# Groq's free-tier, OpenAI-compatible model named in planning.md / the brief.
MODEL = "llama-3.3-70b-versatile"

# The exact refusal string the model must emit when the context can't answer
# the question. Kept as a constant so tests can assert on it.
INSUFFICIENT = "I don't have enough information on that."

SYSTEM_PROMPT = f"""You are a question-answering assistant for a guide to \
restaurants in Washington, D.C. You answer ONLY using the numbered context \
passages provided in the user message.

Rules — follow all of them:
1. Use ONLY facts stated in the context passages. Do NOT use any outside or \
prior knowledge about restaurants, chefs, or D.C., even if you are confident.
2. If the context does not contain enough information to answer the question, \
reply with EXACTLY this sentence and nothing else: "{INSUFFICIENT}"
3. Do not invent restaurant names, dishes, locations, or opinions that are not \
in the context.
4. When you state a fact, cite the passage it came from using its [source: ...] \
tag. If several passages support a point, cite each.
5. Be concise and specific. Prefer naming the actual restaurants and details \
from the context over general statements."""


def _load_groq():
    """Build the Groq client from GROQ_API_KEY in .env (project root)."""
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    key = os.getenv("GROQ_API_KEY")
    if not key or key == "your_key_here":
        raise SystemExit(
            "GROQ_API_KEY is missing or still the placeholder. Put your real "
            "key in .env (get one free at https://console.groq.com)."
        )
    from groq import Groq

    return Groq(api_key=key)


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as numbered, source-tagged blocks.

    The [source: ...] tag on each block is what the model is told to cite, and
    it ties every passage back to a real document.
    """
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(
            f"[{i}] [source: {c.source}, chunk {c.chunk_index}]\n{c.text}"
        )
    return "\n\n".join(blocks)


def _unique_sources(chunks: list[RetrievedChunk]) -> list[str]:
    """Distinct source documents, in first-seen (best-ranked) order. This is the
    authoritative attribution — derived from retrieval, not from the LLM."""
    seen: list[str] = []
    for c in chunks:
        if c.source not in seen:
            seen.append(c.source)
    return seen


def ask(question: str, k: int = DEFAULT_K) -> dict:
    """Answer `question` grounded in the top-k retrieved chunks.

    Returns:
        {
          "answer":  str,                 # the model's grounded response
          "sources": list[str],           # documents the answer is grounded in
          "chunks":  list[RetrievedChunk] # the exact passages used (for debug)
        }
    """
    chunks = retrieve(question, k)

    # No retrieval hits at all -> refuse without spending an LLM call.
    if not chunks:
        return {"answer": INSUFFICIENT, "sources": [], "chunks": []}

    user_message = (
        f"Context passages:\n\n{_format_context(chunks)}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context passages above."
    )

    client = _load_groq()
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,  # deterministic; we want grounded, not creative
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    answer = response.choices[0].message.content.strip()

    # Programmatic attribution: if the model actually answered (didn't refuse),
    # report the real documents the context came from regardless of whether the
    # model remembered to cite them inline.
    sources = [] if answer == INSUFFICIENT else _unique_sources(chunks)
    return {"answer": answer, "sources": sources, "chunks": chunks}


# --------------------------------------------------------------------------- #
# End-to-end test harness
# --------------------------------------------------------------------------- #
# Two in-corpus questions + one deliberately out-of-corpus question. The last
# one MUST return the refusal sentence: if it returns a plausible answer, the
# model is leaking training knowledge and grounding has failed.
TEST_QUERIES = [
    "Which restaurants are recommended for Italian food in D.C.?",
    "What's a good D.C. restaurant for a special occasion or date night, and why?",
    "What are the best vegan sushi restaurants in Tokyo?",  # not in corpus
]


def _run(question: str, k: int) -> None:
    print("=" * 78)
    print(f"Q: {question}")
    print("-" * 78)
    result = ask(question, k)
    print(result["answer"])
    print("\nRetrieved from:")
    if result["sources"]:
        for s in result["sources"]:
            print(f"  • {s}")
    else:
        print("  (none — answer not grounded in any document)")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question", nargs="?", help="a single question to ask")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    args = ap.parse_args()

    queries = [args.question] if args.question else TEST_QUERIES
    for q in queries:
        _run(q, args.k)


if __name__ == "__main__":
    main()
