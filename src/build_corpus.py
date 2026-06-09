"""
Milestone 3 — Document ingestion, cleaning, and chunking.

Pipeline:
  documents/raw_html/*.html   (raw saved pages)
    -> documents/raw_text/*.txt   (raw extracted text, consistent format, NO cleaning)
    -> documents/clean/*.txt      (cleaned: nav/ads/boilerplate/entities removed)
    -> documents/chunks.jsonl     (chunked per planning.md: ~600 chars, ~75 overlap)

Run:  .venv/bin/python src/build_corpus.py
"""

import html
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW_HTML_DIR = ROOT / "documents" / "raw_html"
RAW_TEXT_DIR = ROOT / "documents" / "raw_text"
CLEAN_DIR = ROOT / "documents" / "clean"
CHUNKS_PATH = ROOT / "documents" / "chunks.jsonl"

# ---------------------------------------------------------------------------
# Chunking parameters (from planning.md — keep these in sync with that file)
# ---------------------------------------------------------------------------
CHUNK_SIZE = 600   # characters
OVERLAP = 75       # characters

# ---------------------------------------------------------------------------
# Cleaning configuration
# ---------------------------------------------------------------------------
# Whole tags whose contents are never substantive content.
DROP_TAGS = [
    "script", "style", "nav", "header", "footer", "aside", "form",
    "noscript", "iframe", "svg", "button", "figure", "figcaption",
]

# Elements whose class/id matches this are boilerplate (menus, ads, cookie
# banners, share/subscribe widgets, comments, related-posts, etc.).
DROP_PATTERN = re.compile(
    r"(cookie|consent|gdpr|banner|advert|\bads?\b|sponsor|share|social|"
    r"subscribe|newsletter|signup|sign-up|comment|related|recommend|popup|"
    r"modal|menu|navbar|nav-|sidebar|footer|header|breadcrumb|pagination|"
    r"search|promo|widget|cta|paywall|read-more)",
    re.I,
)

# A surviving line shorter than this is usually boilerplate UNLESS it looks
# like a short heading/restaurant name (kept by the name heuristic below).
MIN_LINE_LEN = 25

# Exact UI fragments that survive as short lines on JS-rendered pages
# (Infatuation/Yelp-style players, rating legends, buttons).
JUNK_LINE = re.compile(
    r"^(pause|play|mute|unmute|save spot|save|share|read more|learn more|"
    r"sign in|sign up|log in|subscribe|follow|menu|home|next|previous|prev|"
    r"loading|advertisement|sponsored|view review|the review|see all|"
    r"show more|show less|back to top|skip to content|our ratings? mean|"
    r"what our ratings mean|unrated|none)$",
    re.I,
)

# Pure symbols / price tiers / rating tokens like "$", "$$$", "6s", "1-5", ":".
JUNK_TOKEN = re.compile(r"^[\W\d]+$|^\d+s$|^\$+$", re.I)


def _looks_like_name(line: str) -> bool:
    """Short line worth keeping: a title-cased heading or restaurant name
    (2+ words, starts uppercase) rather than a one-word UI button."""
    words = line.split()
    return len(words) >= 2 and line[:1].isupper()


def extract_raw_text(raw_html: str) -> str:
    """Pull all visible text out of the page with NO cleaning. Consistent
    format we save before cleaning so the before/after is auditable."""
    soup = BeautifulSoup(raw_html, "lxml")
    text = html.unescape(soup.get_text(separator="\n"))
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def clean_html(raw_html: str) -> str:
    """Strip boilerplate and return only substantive content as paragraphs
    separated by blank lines."""
    soup = BeautifulSoup(raw_html, "lxml")

    # 1. Remove non-content tags entirely.
    for tag in soup(DROP_TAGS):
        tag.decompose()

    # 2. Remove elements whose class/id looks like boilerplate. Two guards:
    #    - skip already-removed elements (decomposing a parent sets attrs=None);
    #    - never drop an element that holds a lot of text. Boilerplate widgets
    #      are small; a large container only matched by an unlucky class-name
    #      substring (e.g. a Substack post wrapped in "newsletter-post") is real
    #      content and must be kept.
    CONTENT_GUARD = 200  # chars of text above which we treat el as content
    for el in soup.find_all(attrs={"class": True}):
        if el.attrs is None:
            continue
        classes = " ".join(el.get("class") or [])
        if DROP_PATTERN.search(classes) and len(el.get_text(strip=True)) <= CONTENT_GUARD:
            el.decompose()
    for el in soup.find_all(attrs={"id": True}):
        if el.attrs is None:
            continue
        if DROP_PATTERN.search(el.get("id") or "") and len(el.get_text(strip=True)) <= CONTENT_GUARD:
            el.decompose()

    # 3. Pick the content region with the MOST text. Some pages carry a decoy
    #    <article> (e.g. Infatuation's 142-char stub) while the real reviews
    #    live in <main>, so first-found is wrong — go by text length.
    candidates = [c for c in (soup.find("article"), soup.find("main"),
                              soup.body) if c is not None]
    main = max(candidates, key=lambda c: len(c.get_text()), default=soup)

    # 4. Pull all remaining text (covers <div>/<span> content on JS-rendered
    #    pages too), then filter line by line: drop UI fragments, pure
    #    symbol/rating tokens, and short lines that are not headings/names.
    text = html.unescape(main.get_text(separator="\n"))
    lines = []
    seen = set()
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line or line in seen:
            continue
        if JUNK_LINE.match(line) or JUNK_TOKEN.match(line):
            continue
        if len(line) < MIN_LINE_LEN and not _looks_like_name(line):
            continue
        seen.add(line)
        lines.append(line)

    return "\n\n".join(lines)


def _split_by_chars(s: str, size: int, overlap: int) -> list[str]:
    """Sliding-window split for a single oversized paragraph."""
    out = []
    start = 0
    while start < len(s):
        out.append(s[start:start + size].strip())
        if start + size >= len(s):
            break
        start += size - overlap
    return [c for c in out if c]


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = OVERLAP) -> list[str]:
    """Recursive chunking: pack whole paragraphs up to chunk_size; split any
    single paragraph that is itself too large; carry `overlap` trailing chars
    between chunks so an opinion on a boundary survives intact."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_by_chars(para, chunk_size, overlap))
            continue

        if not current:
            current = para
        elif len(current) + 1 + len(para) <= chunk_size:
            current += "\n" + para
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail + " " + para).strip() if tail else para

    if current:
        chunks.append(current)

    return [c.strip() for c in chunks if c.strip()]


def main() -> None:
    RAW_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    html_files = sorted(RAW_HTML_DIR.glob("*.html"))
    if not html_files:
        print(f"No HTML files found in {RAW_HTML_DIR}. Add your sources first.")
        return

    all_chunks = []
    per_doc_clean = {}

    for path in html_files:
        raw_html = path.read_text(encoding="utf-8", errors="ignore")
        source = path.stem

        raw_text = extract_raw_text(raw_html)
        (RAW_TEXT_DIR / f"{source}.txt").write_text(raw_text, encoding="utf-8")

        cleaned = clean_html(raw_html)
        (CLEAN_DIR / f"{source}.txt").write_text(cleaned, encoding="utf-8")
        per_doc_clean[source] = cleaned

        chunks = chunk_text(cleaned)
        for i, chunk in enumerate(chunks):
            all_chunks.append({"source": source, "chunk_id": i, "text": chunk})

        print(f"{source:18s}  raw {len(raw_text):>7,} -> clean "
              f"{len(cleaned):>7,} chars  ->  {len(chunks):>3} chunks")

    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for rec in all_chunks:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nTotal: {len(all_chunks)} chunks across {len(html_files)} documents")
    print(f"Saved -> {CHUNKS_PATH.relative_to(ROOT)}")

    # --- Inspect one full cleaned document --------------------------------
    sample_source = next(iter(per_doc_clean))
    print("\n" + "=" * 78)
    print(f"ONE CLEANED DOCUMENT  ({sample_source})  — first 1500 chars")
    print("=" * 78)
    print(per_doc_clean[sample_source][:1500])

    # --- Inspect 5 representative chunks (spread across the corpus) --------
    print("\n" + "=" * 78)
    print("5 REPRESENTATIVE CHUNKS")
    print("=" * 78)
    if all_chunks:
        step = max(1, len(all_chunks) // 5)
        picks = [all_chunks[i] for i in range(0, len(all_chunks), step)][:5]
        for rec in picks:
            print(f"\n--- {rec['source']} #{rec['chunk_id']} "
                  f"({len(rec['text'])} chars) ---")
            print(rec["text"])


if __name__ == "__main__":
    main()
