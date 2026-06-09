# The Unofficial Guide — Project 1

A retrieval-augmented (RAG) question-answering system for **the best restaurants
in Washington, D.C.** It ingests opinionated dining guides and reviews, embeds
them locally, retrieves the most relevant passages for a question, and has an
LLM answer **only** from those passages — citing the documents it used.

**Run it:**
```bash
.venv/bin/python src/build_corpus.py     # 1. ingest + chunk  -> documents/chunks.jsonl
.venv/bin/python src/embed_index.py      # 2. embed + index   -> chroma_db/
.venv/bin/python src/generate.py         # 3. test grounded generation (CLI)
.venv/bin/python app.py                  # 4. Gradio UI at http://localhost:7860
```

---

## Domain

My system covers **the best restaurants to eat at in Washington, D.C.** — which
places are worth going to, what the food and atmosphere are like, and which spots
fit a particular cuisine or occasion.

This knowledge is valuable and hard to find through official channels because
"best restaurant" is inherently subjective and opinion-driven. Official sources
(a restaurant's own website, a chamber-of-commerce listing) describe a place the
way it wants to be seen; they don't tell you whether the pasta is actually good,
whether the room is romantic, or whether a critic would send an out-of-town
visitor there. The useful signal lives in critics' guides, local newsletters,
and forum threads — scattered across many sites, each with its own bias. A RAG
system that pulls those perspectives together and answers a specific question
("good for a date night, and why?") is more useful than any single official page.

---

## Document Sources

I targeted ten sources spanning critic guides, a local resident's newsletter, a
travel blog, and aggregator/listing sites so that opinions came from different
perspectives. Five of the ten were successfully saved as HTML and ingested into
the corpus for this milestone (the JS-heavy aggregators — Yelp, Tripadvisor,
Ultimate DC Dining, OneGirlWholeWorld — and the Reddit thread did not yield clean
extractable text from a saved page and were left out rather than ingested as
boilerplate). The five ingested sources are marked **✓ ingested** below.

| # | Source | Type | URL or file path | In corpus |
|---|--------|------|-----------------|-----------|
| 1 | Rick Eats DC — Dining Guide (Top 25) | Critic blog | https://rickeatsdc.com/rick-eats-dc-dining-guide-2/ | ✓ ingested (`01_rickeatsdc`) |
| 2 | Ultimate DC Dining — Top 10 | Listing site | https://www.ultimatedcdining.com/top-10 | not ingested |
| 3 | One Girl, Whole World — DC foodie guide | Travel blog | https://onegirlwholeworld.com/.../where-to-eat-drink-washington-dc-foodie-guide/ | not ingested |
| 4 | r/washingtondc — "Must try restaurants in DC" | Reddit thread | https://www.reddit.com/r/washingtondc/comments/1dic0f2/must_try_restaurants_in_dc/ | not ingested |
| 5 | Natalie Compton — "My very biased list of DC's best restaurants" | Substack newsletter | https://nataliecompton.substack.com/p/my-very-biased-list-of-dcs-best-restaurants | ✓ ingested (`05_substack`) |
| 6 | Tripadvisor — Washington DC restaurants | Aggregator | https://www.tripadvisor.com/Restaurants-g28970-Washington_DC_District_of_Columbia.html | not ingested |
| 7 | The Infatuation — Where to eat in DC | Critic guide | https://www.theinfatuation.com/washington-dc/guides/where-to-eat-washington-dc | ✓ ingested (`07_infatuation`) |
| 8 | BucketListly — Best cafes & restaurants in DC | Travel blog | https://www.bucketlistly.blog/posts/washington-dc-best-cafes-restaurants | ✓ ingested (`08_bucketlistly`) |
| 9 | Yelp — Restaurants open now, DC | Aggregator | https://www.yelp.com/search?find_desc=Restaurants+Open+Now&find_loc=Washington%2C+DC | not ingested |
| 10 | Washingtonian — Best Restaurants | Magazine | https://washingtonian.com/best/restaurants/ | ✓ ingested (`10_washingtonian`) |

---

## Chunking Strategy

**Chunk size:** 600 characters (target cap), implemented in
[src/build_corpus.py](src/build_corpus.py).

**Overlap:** 75 characters carried from the tail of one chunk into the start of
the next.

**Preprocessing before chunking:** Each saved HTML page goes through a cleaning
pass with BeautifulSoup that (1) decomposes non-content tags (`script`, `style`,
`nav`, `header`, `footer`, `aside`, `form`, etc.), (2) removes elements whose
class/id matches boilerplate patterns (cookie banners, share/subscribe widgets,
related-posts, pagination) *unless* the element holds a lot of text, (3) selects
the densest content region (`<article>`/`<main>`/`<body>`) by text length so a
decoy stub doesn't win over the real reviews, and (4) drops UI fragments, pure
symbol/rating tokens, and short non-heading lines. The cleaned text is then
chunked recursively: whole paragraphs are packed up to the 600-char cap, and any
single paragraph larger than the cap is sliding-window split.

**Why these choices fit my documents:** My sources are mostly multi-sentence
review paragraphs — a critic describing one restaurant's dishes and vibe. 600
characters is large enough to keep a single restaurant's review together in one
chunk (so its food + atmosphere stay in the same embedding) but small enough not
to blur two different restaurants into one vector. The 75-char overlap is a
safety margin so an opinion that lands right on a chunk boundary still appears
intact in one of the two chunks.

**Final chunk count:** **160 chunks** across the 5 ingested documents.

---

## Embedding Model

**Model used:** `all-MiniLM-L6-v2` via `sentence-transformers` — a 384-dimension
model that runs locally with no API key and no rate limits. Loaded with
`SentenceTransformer("all-MiniLM-L6-v2")` in
[src/vector_store.py](src/vector_store.py), embeddings normalized to unit length
and compared with **cosine distance** in ChromaDB.

**Production tradeoff reflection:** If I were deploying this for real users and
cost were not a constraint, I'd weigh moving to a larger API-hosted embedding
model (e.g. OpenAI `text-embedding-3-large` or a Cohere/Voyage embedding model):

- **Domain accuracy:** A larger model would likely distinguish my restaurants
  more finely — my failure case below (The Dabney) shows MiniLM letting a short
  restaurant mention get swamped by the surrounding review. A higher-capacity
  model captures more of that fine-grained signal.
- **Context length:** MiniLM truncates at 256 word-pieces, so a 600-char chunk is
  fine, but a model with a longer context window would let me embed larger,
  more complete reviews per vector without truncation.
- **Multilingual:** Not important for D.C. English-language guides today, but a
  multilingual model would matter if I added non-English sources.
- **Cost / latency / privacy:** The tradeoff against all of the above is that an
  API model adds per-call cost, network latency, and a rate limit, and sends my
  corpus to a third party. MiniLM runs free and offline, which is why it's the
  right default for a project at this scale.

---

## Grounded Generation

**System prompt grounding instruction.** Grounding is *enforced*, not suggested.
The system prompt in [src/generate.py](src/generate.py) gives the model
non-negotiable rules and a fixed refusal string:

> You answer ONLY using the numbered context passages provided in the user
> message.
> 1. Use ONLY facts stated in the context passages. Do NOT use any outside or
>    prior knowledge about restaurants, chefs, or D.C., even if you are confident.
> 2. If the context does not contain enough information to answer the question,
>    reply with EXACTLY this sentence and nothing else: "I don't have enough
>    information on that."
> 3. Do not invent restaurant names, dishes, locations, or opinions that are not
>    in the context.
> 4. When you state a fact, cite the passage it came from using its [source: ...]
>    tag.

Structural choices that reinforce this: the LLM runs at `temperature=0`
(deterministic, not creative); the retrieved chunks are formatted as **numbered,
source-tagged blocks** (`[1] [source: 05_substack, chunk 5]`) so every fact has a
citable origin; and if retrieval returns no chunks at all, the system returns the
refusal without even calling the LLM.

**How source attribution is surfaced.** Attribution is **programmatically
guaranteed**, not left to the model. After generation, `ask()` builds the source
list directly from the chunks that were actually retrieved
(`_unique_sources(chunks)`), so the "Retrieved from" list is the true set of
documents the answer was grounded in — even if the model forgets to cite inline.
The model is *also* told to cite `[source: ...]` tags in its prose so individual
claims stay traceable, but the authoritative list comes from code. When the model
returns the refusal sentence, the source list is deliberately empty (nothing was
grounded), which is why the unanswerable questions below show "none."

---

## Evaluation Report

All 5 questions were run through the end-to-end system (`src/generate.py`) at
k = 4. Responses are summarized; full transcripts were captured during testing.

| # | Question | Expected answer | System response (summarized) | Retrieval quality | Response accuracy |
|---|----------|-----------------|------------------------------|-------------------|-------------------|
| 1 | What are the best Michelin-starred restaurants in D.C., according to these guides? | A list of named Michelin-starred spots the guides cite | *"I don't have enough information on that."* | Off-target | Partially accurate — honest refusal; corpus has no Michelin list (word appears once, as an aside) |
| 2 | What do reviewers say about **The Dabney** — food and atmosphere? | A short summary of the Dabney's cuisine / dishes / vibe | *"I don't have enough information on that."* | Off-target | **Inaccurate (failure case)** — the info is technically in the corpus but retrieval missed it |
| 3 | Which restaurants are recommended for **Italian** food in D.C.? | The Italian spots named across the sources | "The Red Hen — terrific pastas and lovely salads" `[01_rickeatsdc]` | Partially relevant | Accurate — Red Hen is a real, correctly-cited Italian-leaning rec (though it missed others, e.g. L'Ardente) |
| 4 | What's a good D.C. restaurant for a **special occasion / date night**, and why? | Romantic/upscale spots with the reason | "Bar Del Monte — seasonal, delicate food, dreamy wine list, airy and romantic space" `[05_substack]` | Relevant | Accurate — directly supported by and cited to the source |
| 5 | What is the most **common cuisine** among top-rated D.C. restaurants? *(intentional failure case)* | Hard — requires aggregating the whole corpus, not top-k | *"I don't have enough information on that."* | Off-target | Accurate behavior — correctly declined to fabricate a count it couldn't compute from 4 chunks |

**Retrieval quality:** Relevant / Partially relevant / Off-target
**Response accuracy:** Accurate / Partially accurate / Inaccurate

A note on Q5 (the planned failure case): I expected the system to *guess* a
cuisine from its 4 retrieved chunks. Instead, the strict grounding made it
**refuse** — arguably a better outcome, but it confirms the underlying
limitation: top-k retrieval cannot answer a question that requires aggregating
across the entire corpus, because no single set of 4 chunks contains the count.

---

## Failure Case Analysis

**Question that failed:** "What do reviewers say about **The Dabney** — what's the
food and atmosphere like?" (Evaluation Q2)

**What the system returned:** *"I don't have enough information on that."* — with
no sources. The expected answer was a short summary of The Dabney's food and
atmosphere.

**Root cause (tied to a specific pipeline stage):** This is a combined
**embedding + chunking** failure, not a generation failure. The phrase "The
Dabney" appears in the corpus exactly **once**, and only as a three-word aside
inside a 600-character chunk that is actually a review of a *different*
restaurant:

> "...Like Maydan — and to a lesser extent **The Dabney** and Centrolina —
> Albi's open fire creates a primal feeling of safety and community..."
> *(`01_rickeatsdc`, chunk 8 — a chunk about Albi/Yellow and Chef Rafidi)*

Because that chunk's embedding is dominated by the Albi review around it, the
three words "The Dabney" contribute almost no signal to the 384-dim vector. When
I embed the query "The Dabney — food and atmosphere," the nearest chunks
(distances 0.514–0.596, all weak) are generic restaurant-list passages that never
mention The Dabney at all; the one chunk that *does* name it never even enters the
top-4. The generation stage then did exactly what it should — rather than
hallucinate a Dabney review from training knowledge, it refused. So the system
behaved *correctly* (no fabrication) but *failed to answer* a question whose
answer is, barely, present in the corpus.

**What I would change to fix it:** The real fix is at ingestion, not retrieval:
the corpus lacks a source that actually *reviews* The Dabney — it's only ever
name-dropped. I'd add a source with a dedicated Dabney review (one of the
not-yet-ingested sources, or the Washingtonian individual review page). Secondary
mitigations within the existing pipeline: (a) retrieve more chunks (k=6–8) and let
the LLM filter, raising the chance the buried-mention chunk surfaces; or (b) chunk
more finely so a single sentence's mention isn't diluted by 550 characters of an
unrelated review — though that trades away the "keep a full review together"
benefit that helps Q4. The cleanest answer is better corpus coverage.

---

## Spec Reflection

**One way the spec helped me during implementation.** The Architecture diagram
and the Chunking Strategy / Retrieval Approach sections in `planning.md` pinned
down concrete, unambiguous parameters *before* any code existed — 600-char chunks
with 75-char overlap, `all-MiniLM-L6-v2` at 384 dims, k = 4, ChromaDB for the
vector store, Groq's `llama-3.3-70b-versatile` for generation. When I prompted the
AI to build each stage, those numbers translated straight into named constants
(`CHUNK_SIZE`, `DEFAULT_K`, `MODEL_NAME`), so the embedding stage and the
retrieval stage were guaranteed to agree on the model and the distance space.
Having the five-stage diagram also meant each generated module had a clear,
single responsibility instead of one tangled script.

**One way my implementation diverged from the spec, and why.** Two divergences.
First, the plan listed 10 sources, but only 5 cleanly ingested — the JS-rendered
aggregators (Yelp, Tripadvisor) and the Reddit thread didn't yield extractable
text from a saved page, so I left them out rather than poison the corpus with
navigation boilerplate. That thinner corpus is the direct cause of the Michelin
(Q1) and Dabney (Q2) gaps. Second, `planning.md` didn't specify a distance metric,
and ChromaDB defaults to squared-L2; I overrode it to **cosine** because that's
the metric `all-MiniLM` embeddings are trained for and it puts distances on the
0-to-1 scale the assignment's examples use. The plan also expected Q5 to produce a
wrong *guess*; my grounding turned out stricter than anticipated and it refused
instead, which I documented rather than loosened.

---

## AI Usage

I used **Claude (Claude Code)** throughout, directing it with the specific
sections of `planning.md` as the spec.

**Instance 1 — Embedding + retrieval (Milestone 4)**

- *What I gave the AI:* My Architecture diagram and Retrieval Approach section from
  `planning.md`, plus the existing ingestion output format
  (`documents/chunks.jsonl` records of `{source, chunk_id, text}`). I asked it to
  implement the embedding step (load chunks, embed with `all-MiniLM-L6-v2`, store
  in ChromaDB with source metadata) and a retrieval function.
- *What it produced:* Three modules —
  [src/vector_store.py](src/vector_store.py) (shared model/collection config),
  [src/embed_index.py](src/embed_index.py) (the indexer), and
  [src/retrieve.py](src/retrieve.py) (`retrieve(query, k=4)` returning chunks with
  source + distance) — plus a test harness over my eval queries.
- *What I changed or overrode:* I directed it to set the ChromaDB collection to
  **cosine** distance (`hnsw:space: cosine`) instead of accepting Chroma's default
  squared-L2, so the distance scores would match the 0.18-good / 0.61-bad scale in
  the assignment. I also had it compute embeddings explicitly and hand them to
  Chroma rather than relying on Chroma's built-in default embedder, so the model
  used for indexing is provably identical to the one used for queries.

**Instance 2 — Grounded generation (Milestone 5)**

- *What I gave the AI:* My grounding requirement (answer from retrieved context
  only, with source attribution), the desired output format (answer + source
  list), and the Groq `llama-3.3-70b-versatile` target from my plan.
- *What it produced:* [src/generate.py](src/generate.py) with `ask()` (retrieve →
  prompt → Groq → `{answer, sources, chunks}`) and a strict system prompt, plus
  the [app.py](app.py) Gradio interface.
- *What I changed or overrode:* I tightened the grounding from *suggested* to
  *enforced* — a fixed, exact refusal sentence the model must emit verbatim when
  context is insufficient, and an explicit "do not use prior knowledge even if you
  are confident" rule. Most importantly, I overrode attribution to be
  **programmatic**: the "Retrieved from" list is built in code from the chunks
  retrieval actually returned, not from whatever the LLM chooses to cite, so
  attribution can't silently go missing. I verified this on an out-of-corpus
  question ("vegan sushi in Tokyo"), which correctly returned the refusal with no
  sources.

---

## Demo Video

<!-- Paste your 3–5 minute demo video link here before submitting.
     The video should show: 3+ queries with visible source citations; one query
     where retrieval + generation both work well (e.g. the date-night question);
     one query where the system struggles (the Dabney failure case) with narration
     of what went wrong; and a brief walkthrough of this Evaluation Report. -->

_Link: (https://www.loom.com/share/2ba65370a499456c99a9aa9073da5790)
