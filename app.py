"""Milestone 5 — query interface (Gradio web UI).

The full RAG pipeline behind a text box: type a question about D.C. restaurants,
get a grounded answer plus the documents it was drawn from.

Run:  .venv/bin/python app.py
Then open http://localhost:7860
"""

import sys
from pathlib import Path

# generate.py / retrieve.py / vector_store.py live in src/ and import each other
# by bare name, so put src/ on the path before importing.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr

from generate import ask


def handle_query(question: str):
    """Run one question through the pipeline and format it for the UI."""
    question = (question or "").strip()
    if not question:
        return "Please type a question above.", ""

    result = ask(question)
    answer = result["answer"]
    sources = "\n".join(f"• {s}" for s in result["sources"]) or "—"
    return answer, sources


EXAMPLES = [
    "Which restaurants are recommended for Italian food in D.C.?",
    "What's a good D.C. restaurant for a special occasion or date night?",
    "What do reviewers say about The Red Hen?",
]

with gr.Blocks(title="The Unofficial Guide — D.C. Dining") as demo:
    gr.Markdown(
        "# 🍽️ The Unofficial Guide to D.C. Dining\n"
        "Ask about restaurants in Washington, D.C. Answers are grounded **only** "
        "in the ingested guides and reviews — if the documents don't cover your "
        "question, the assistant will say so."
    )
    inp = gr.Textbox(
        label="Your question",
        placeholder="e.g. Which restaurants are recommended for Italian food in D.C.?",
    )
    btn = gr.Button("Ask", variant="primary")
    answer = gr.Textbox(label="Answer", lines=8)
    sources = gr.Textbox(label="Retrieved from", lines=4)

    gr.Examples(examples=EXAMPLES, inputs=inp)

    btn.click(handle_query, inputs=inp, outputs=[answer, sources])
    inp.submit(handle_query, inputs=inp, outputs=[answer, sources])


if __name__ == "__main__":
    demo.launch()
