"""Milestone 3 — Document ingestion + chunking.

Loads every document in documents/, cleans it (strips HTML/boilerplate,
normalizes whitespace), and splits it into overlapping chunks sized to match
the Chunking Strategy in planning.md:

    chunk size : ~600 characters  (target cap)
    overlap    : ~75 characters

Chunking is *recursive*: it first tries to keep paragraph boundaries intact,
then falls back to sentence boundaries, then to a hard character split only if
a single sentence is longer than the chunk cap. This keeps individual
restaurant reviews together where possible (see planning.md risk #2).

Supported file types in documents/:
    .txt .md            plain text
    .html .htm          HTML (tags stripped; <script>/<style>/<nav> dropped)
    .pdf                only if `pdfplumber` is installed (optional)

Output: chunks.json — a list of {id, text, source, chunk_index, char_count}
records ready for the embedding stage (Milestone 4).

Usage:
    python chunk_documents.py
    python chunk_documents.py --chunk-size 600 --overlap 75 --docs documents
"""

from __future__ import annotations

import argparse
import json
import re
from html.parser import HTMLParser
from pathlib import Path

# Defaults pulled straight from planning.md's Chunking Strategy / Architecture.
DEFAULT_CHUNK_SIZE = 600
DEFAULT_OVERLAP = 75
DEFAULT_DOCS_DIR = "documents"
DEFAULT_OUTPUT = "chunks.json"

SUPPORTED_SUFFIXES = {".txt", ".md", ".html", ".htm", ".pdf"}


# --------------------------------------------------------------------------- #
# Loading + cleaning
# --------------------------------------------------------------------------- #
class _HTMLTextExtractor(HTMLParser):
    """Pulls visible text out of HTML, dropping non-content tags.

    Uses only the standard library so the script runs before any pip installs.
    Content inside <script>, <style>, <nav>, <header>, <footer> is discarded,
    and block-level tags become newlines so paragraph structure survives for
    the chunker.
    """

    _SKIP = {"script", "style", "noscript", "nav", "header", "footer", "svg"}
    _BLOCK = {
        "p", "div", "br", "li", "ul", "ol", "section", "article",
        "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag in self._BLOCK:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def _strip_html(raw: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(raw)
    return parser.get_text()


def _read_pdf(path: Path) -> str:
    try:
        import pdfplumber  # optional dependency
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            f"{path.name} is a PDF but pdfplumber is not installed. "
            "Run: pip install pdfplumber"
        ) from exc

    pages: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return "\n\n".join(pages)


def clean_text(text: str) -> str:
    """Normalize whitespace after extraction.

    Collapses runs of spaces/tabs, trims each line, and collapses 3+ blank
    lines down to a single blank line so paragraph boundaries stay meaningful
    for the chunker.
    """
    # Normalize newlines and non-breaking spaces.
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    # Collapse horizontal whitespace.
    text = re.sub(r"[ \t]+", " ", text)
    # Trim each line.
    text = "\n".join(line.strip() for line in text.split("\n"))
    # Collapse 3+ newlines into a paragraph break (one blank line).
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_document(path: Path) -> str:
    """Read one file and return cleaned plain text."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        raw = _read_pdf(path)
    else:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        if suffix in {".html", ".htm"}:
            raw = _strip_html(raw)
    return clean_text(raw)


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def _split_sentences(text: str) -> list[str]:
    """Naive sentence split on ., !, ? followed by whitespace."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def _hard_split(text: str, chunk_size: int) -> list[str]:
    """Last resort: slice an over-long sentence into chunk_size pieces."""
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _pieces(text: str, chunk_size: int) -> list[str]:
    """Break text into units no larger than chunk_size.

    Tries paragraphs first, then sentences, then a hard character split. These
    units are packed into final chunks by `chunk_text`.
    """
    units: list[str] = []
    for para in re.split(r"\n{2,}", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            units.append(para)
            continue
        # Paragraph too big — drop to sentences.
        for sentence in _split_sentences(para):
            if len(sentence) <= chunk_size:
                units.append(sentence)
            else:
                units.extend(_hard_split(sentence, chunk_size))
    return units


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks of ~chunk_size characters.

    Greedily packs paragraph/sentence units up to chunk_size. Between
    consecutive chunks it carries the trailing ~`overlap` characters forward so
    information split across a boundary still appears in both chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    units = _pieces(text, chunk_size)
    chunks: list[str] = []
    current = ""

    for unit in units:
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= chunk_size:
            current = f"{current} {unit}"
        else:
            chunks.append(current)
            # Seed the next chunk with the overlap tail of this one.
            tail = current[-overlap:] if overlap else ""
            current = f"{tail} {unit}".strip() if tail else unit

    if current:
        chunks.append(current)
    return chunks


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def build_chunks(docs_dir: Path, chunk_size: int, overlap: int) -> list[dict]:
    files = sorted(
        p for p in docs_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        print(
            f"No supported documents found in {docs_dir}/ "
            f"(looked for {', '.join(sorted(SUPPORTED_SUFFIXES))}).\n"
            "Save your sources there, then re-run this script."
        )
        return []

    records: list[dict] = []
    for path in files:
        try:
            text = load_document(path)
        except Exception as exc:  # noqa: BLE001 - report and keep going
            print(f"  ! skipped {path.name}: {exc}")
            continue
        if not text:
            print(f"  ! {path.name}: no extractable text, skipped")
            continue

        chunks = chunk_text(text, chunk_size, overlap)
        for i, chunk in enumerate(chunks):
            records.append(
                {
                    "id": f"{path.stem}_{i}",
                    "text": chunk,
                    "source": path.name,
                    "chunk_index": i,
                    "char_count": len(chunk),
                }
            )
        print(f"  {path.name}: {len(text):>6} chars -> {len(chunks):>3} chunks")

    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docs", default=DEFAULT_DOCS_DIR, help="documents directory")
    ap.add_argument("--output", default=DEFAULT_OUTPUT, help="output JSON file")
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    args = ap.parse_args()

    docs_dir = Path(args.docs)
    if not docs_dir.is_dir():
        raise SystemExit(f"documents directory not found: {docs_dir}")

    print(f"Ingesting from {docs_dir}/  (chunk_size={args.chunk_size}, overlap={args.overlap})")
    records = build_chunks(docs_dir, args.chunk_size, args.overlap)
    if not records:
        return

    Path(args.output).write_text(json.dumps(records, indent=2, ensure_ascii=False))

    sizes = [r["char_count"] for r in records]
    n_sources = len({r["source"] for r in records})
    print(
        f"\nDone: {len(records)} chunks from {n_sources} documents "
        f"-> {args.output}\n"
        f"  chunk size: min={min(sizes)} avg={sum(sizes) // len(sizes)} max={max(sizes)}"
    )


if __name__ == "__main__":
    main()
