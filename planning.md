# Project 1 Planning: The Unofficial Guide

> Write this document before you write any pipeline code.
> Your spec and architecture diagram are what you'll use to direct AI tools (Claude, Copilot, etc.) to generate your implementation — the more specific they are, the more useful the generated code will be.
> Update the Retrieval Approach and Chunking Strategy sections if you change your approach during implementation.
> Update this file before starting any stretch features.

---

## Domain

<!-- What domain did you choose? Why is this knowledge valuable and hard to find through official channels? -->
     - I chose "best places to eat in D.C." since there are alot of nice restraunts in the area for people to chose from. This is valauble and to find through official channels since there can be alot of bias based on different people's taste on food/
---

## Documents

<!-- List your specific sources: URLs, subreddit names, forum threads, or file descriptions.
     Aim for at least 10 sources that together cover different subtopics or perspectives within your domain. -->

| # | Source | Description                   | URL or location |
|---|--------|-------------                  |-----------------|
| 1 | | | |.  Top 25 DC's Restraunts         https://rickeatsdc.com/rick-eats-dc-dining-guide-2/
| 2 | | | |   Top 10 dining restraunts D.C   https://www.ultimatedcdining.com/top-10
| 3 | | | |   Food Guide to eat in D.C.      https://onegirlwholeworld.com/north-america/ where-to-eat-drink-washington-dc-foodie-guide/
| 4 | | | |   Must try restraunts in D.C.    https://www.reddit.com/r/washingtondc/comments/1dic0f2/must_try_restaurants_in_dc/
| 5 | | | |   A local's guide to eating in D.C https://nataliecompton.substack.com/p/my-very-biased-list-of-dcs-best-restaurants
| 6 | | | |   Restraunts in D.C.            https://www.tripadvisor.com/Restaurants-g28970-Washington_DC_District_of_Columbia.html
| 7 | | | |   Where to eat in D.C            https://www.theinfatuation.com/washington-dc/guides/where-to-eat-washington-dc
| 8 | | | |   Top 8 places to eat in D.C.    https://www.bucketlistly.blog/posts/washington-dc-best-cafes-restaurants
| 9 | | | |   Top 10 places to eat in D.C.   https://www.yelp.com/search?find_desc=Restaurants+Open+Now&find_loc=Washington%2C+DC
| 10 | | | |   Best D.C. Restraunts          https://washingtonian.com/best/restaurants/

---

## Chunking Strategy

<!-- How will you split documents into chunks?
     State your chunk size (in tokens or characters), overlap size, and explain why those
     numbers fit the structure of your documents.
     A review-heavy corpus warrants different chunking than a long FAQ. -->

**Chunk size:**
     - 500 to 800 characters
**Overlap:**
     - 50 to 100 charactes for overlap
**Reasoning:**
     - My character chunk size was recommended since my sources do have alot more information provided with their reviews only a small amount of sources have limited amount of information. My reasoning for choosing the overlap creates a safer boundary for chunks to be stored and embeded.

**Implemented values:** 600-character chunks with 75-character overlap (within the ranges above), using recursive paragraph-first chunking with a character-split fallback for oversized paragraphs. See [src/build_corpus.py](src/build_corpus.py). Final count: **160 chunks** across the 5 sources ingested so far.
---

## Retrieval Approach

<!-- Which embedding model are you using (e.g., all-MiniLM-L6-v2 via sentence-transformers)?
     How many chunks will you retrieve per query (top-k)?
     If you were deploying this for real users and cost wasn't a constraint, what tradeoffs
     would you weigh in choosing a different embedding model — context length, multilingual
     support, accuracy on domain-specific text, latency? -->

**Embedding model:**
 - all-MiniLM-L6-v2
**Top-k:**
     - k = 4 chunks per query
**Production tradeoff reflection:**
     - This approach helps with accuaracy on domain-specifc text, context length, and latency
---

## Evaluation Plan

<!-- List your 5 test questions with their expected correct answers.
     Questions should be specific enough that you can judge whether the system's response
     is right or wrong. "What are good dining halls?" is too vague.
     "What do students say about wait times at [dining hall name] during lunch?" is testable. -->

| # | Question |                             Expected answer |
|---|----------|                             -----------------|
| 1 | | | Q: What are the best Michelin-starred restaurants to eat at in D.C., according to these guides?
          A: A list of specific named restaurants the guides cite as Michelin-starred (e.g., the ones named in your Washingtonian / Infatuation sources). Fill in actual names after ingesting.
| 2 | | | Q: What do reviewers say about [specific restaurant, e.g. The Dabney] — what's the food and atmosphere like?
          A: A short summary of the opinions in your sources for that one restaurant (cuisine, standout dishes, vibe). 
| 3 | | | Q: Which restaurants are recommended for [specific cuisine, e.g. Italian] in D.C.?
          A: The specific Italian spots named across your sources. Tests retrieval across multiple reviews for one attribute.
| 4 | | | Q: What's a good D.C. restaurant for a special occasion or date night, and why?
          A: Named spots your guides describe as romantic/upscale, with the reason (ambiance, tasting menu). Tests multi-attribute opinion retrieval.
| 5 | | | Q: (Intentional failure case) What is the most common cuisine among the top-rated D.C. restaurants?
          A: Hard to answer correctly — requires aggregating across the whole corpus, not top-k retrieval. Expected: the system likely guesses from only the 4 retrieved chunks rather than truly counting. Document this in Failure Case Analysis.

---

## Anticipated Challenges

<!-- What could go wrong? Name at least two specific risks with reasoning.
     Consider: noisy or inconsistent documents, missing source attribution, off-topic
     retrieval, chunks that split key information across boundaries. -->

1. - One thing that could go wrong is that there is missing information for some questions, such as asking about the the Michelen star restraunts, which my sources dont contain all of the michlen star restraunts with sources covering all of the different perspectives

2. - Another problem that I can run into is that I could have to large of a chunk size for some of my sources. Most of my sources have paragraphs for their reviews, but some sources are short, which the chunk could capture another restraunt for that chunk causing it to give inaccurate results.

---

## Architecture

<!-- Draw a diagram of your pipeline showing the five stages:
     Document Ingestion → Chunking → Embedding + Vector Store → Retrieval → Generation
     Label each stage with the tool or library you're using.
     You can use ASCII art, a Mermaid diagram, or embed a sketch as an image.
     You'll use this diagram as context when prompting AI tools to implement each stage. -->

┌─────────────────────────────────────────────────────────────┐
│ 1. DOCUMENT INGESTION                                         │
│    D.C. dining guides & reviews (Reddit, Yelp, Washingtonian, │
│    The Infatuation, Tripadvisor…)                             │
│    Tools: saved HTML/text files (+ pdfplumber for any PDFs)   │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. CHUNKING                                                   │
│    Recursive split on review/paragraph boundaries            │
│    ~600 char cap · ~75 char overlap                          │
│    Tool: custom chunk_text() in Python                        │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. EMBEDDING + VECTOR STORE                                   │
│    Chunk → 384-dim vector, stored with source metadata       │
│    Tools: sentence-transformers (all-MiniLM-L6-v2) + ChromaDB│
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. RETRIEVAL                                                  │
│    Embed user query → similarity search → top-k = 4 chunks   │
│    Tool: ChromaDB query()                                     │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. GENERATION                                                 │
│    Retrieved chunks → grounded prompt → answer + citations   │
│    Tool: Groq API (LLM)                                       │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│    QUERY INTERFACE — Gradio or Streamlit (Milestone 5)        │
│    user question ──────────────────────► (back to Retrieval)  │
└─────────────────────────────────────────────────────────────┘

---

## AI Tool Plan

<!-- For each part of the pipeline below, describe:
     - Which AI tool you plan to use (Claude, Copilot, ChatGPT, etc.)

          - The tool I plan on using is Claude

     - What you'll give it as input (which sections of this planning.md, which requirements)

          - I will give it the 10 sources as input from this file

     - What you expect it to produce

          - I expect it to produce accurate information on best restraunts to eat in D.C.

     - How you'll verify the output matches your spec

          - I will verify by asking Claude and reviewing all of the doccuments to see if the results match with the model

     "I'll use AI to help me code" is not a plan.
     "I'll give Claude my Chunking Strategy section and ask it to implement chunk_text()
     with my specified chunk size and overlap" is a plan. -->

**Milestone 3 — Ingestion and chunking:**

**Milestone 4 — Embedding and retrieval:**

**Milestone 5 — Generation and interface:**
