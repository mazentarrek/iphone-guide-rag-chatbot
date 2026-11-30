# iPhone User Guide RAG Chatbot
 
A chatbot that answers questions about the **iPhone User Guide (iOS 7.1)** using
only the content of that guide. Every answer cites the page(s) and section it
came from, and when the guide doesn't cover a question the bot says so instead
of guessing.
 
Built with **LangGraph** (pipeline), **LangChain** (models, vector store),
**Qdrant Cloud** (vector database), **OpenAI** (embeddings and chat) and
**Chainlit** (chat UI), packaged as a single Docker image.
 
---
 
## Quick start (evaluators)
 
The vector index is already populated in Qdrant Cloud, so no ingestion step is
needed: the app answers as soon as it starts.
 
```bash
git clone https://github.com/mazentarrek/iphone-guide-rag-chatbot.git
cd iphone-guide-rag-chatbot
cp .env.example .env          # then fill in the three required values
docker build -t iphone-guide-rag .
docker run --rm -p 8000:8000 --env-file .env iphone-guide-rag
```
 
Open **http://localhost:8000** (the app listens on **port 8000**).
 
> **Note:** `docker run --env-file` does not strip quotes. Write values as
> `KEY=value`, not `KEY="value"`, or the API keys will be rejected.
 
### Environment variables
 
| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | yes | OpenAI API key (embeddings + chat model) |
| `QDRANT_URL` | yes | Qdrant Cloud cluster URL, including `:6333` |
| `QDRANT_API_KEY` | yes | API key for that cluster |
| `EMBEDDING_MODEL` | no | Defaults to `openai:text-embedding-3-small` |
| `CHAT_MODEL` | no | Defaults to `openai:gpt-6-luna` |
| `CHAT_REASONING_EFFORT` | no | Defaults to `low` |
 
Secrets are injected at runtime with `--env-file`; they are never copied into
the image (`.env` is excluded by `.dockerignore`) or committed (`.gitignore`).
 
---
 
## How it works
 
### Architecture
 
```
            OFFLINE (run once)                          ONLINE (every message)
┌──────────────────────────────────────┐   ┌───────────────────────────────────────────┐
│ PDF ─▶ loader ─▶ chunking ─▶ indexing │──▶│ Qdrant Cloud ◀── LangGraph pipeline ◀── Chainlit UI │
└──────────────────────────────────────┘   └───────────────────────────────────────────┘
```
 
| Path | Responsibility |
|---|---|
| `app.py` | Chainlit entry point: sessions, streaming, error messages. No RAG logic. |
| `chatbot/config.py` | Typed settings from environment variables (pydantic-settings). |
| `chatbot/models.py` | The only place models are built (embeddings + chat). |
| `chatbot/vectorstore.py` | Qdrant connection, shared by ingestion and the app. |
| `chatbot/ingestion/` | `loader.py` → `chunking.py` → `indexing.py`. |
| `chatbot/pipeline/` | LangGraph state, nodes, prompts, graph, citation rendering. |
| `scripts/ingest.py` | Runs the ingestion pipeline. |
 
### The LangGraph pipeline
 
```
check_input ─(invalid)─▶ reject_input ─▶ END
    │
    └─▶ analyze_query ─(small talk)─▶ respond_small_talk ─▶ END
            │
            └─▶ retrieve ─▶ grade_documents ─(relevant)─▶ generate ─▶ format_citations ─▶ END
                   ▲              │
                   │              ├─(none relevant, retry left)─▶ rewrite_query ─┐
                   └──────────────┼───────────────────────────────────────────────┘
                                  └─(none relevant, no retry left)─▶ refuse ─▶ END
```
 
| Node | LLM? | What it does |
|---|---|---|
| `check_input` | no | Rejects empty messages and messages over 1,000 characters before any API call. |
| `analyze_query` | yes | Classifies intent (question / small talk) and rewrites the message into a **standalone question** using the conversation history ("Can I schedule it?" → "Can I schedule Airplane Mode…?"). |
| `respond_small_talk` | yes | Replies to greetings and thanks without retrieval, and without stating any facts. |
| `retrieve` | no | Vector search in Qdrant with the standalone question (top 6 chunks). |
| `grade_documents` | yes | Keeps only chunks that explicitly cover the asked-about feature. |
| `rewrite_query` | yes | If nothing is relevant, rephrases the question and searches once more. |
| `refuse` | no | Fixed "not in the guide" message: no LLM, so nothing can be invented. |
| `generate` | yes | Answers **only** from the relevant chunks, citing them as `[n]`. Streamed to the UI. |
| `format_citations` | no | Builds the sources list from chunk **metadata**, keeping only `[n]` markers that point at a real chunk. |
 
**Why a graph and not a chain:** the flow has real decisions: small talk vs.
question, relevant vs. not relevant, retry vs. refuse. Each decision is a node
plus a conditional edge, so every path is explicit, testable and traceable.
 
**Why grading instead of a similarity threshold:** similarity measures topic
closeness, not whether the answer is present. In testing, "How do I use Face
ID?" (not in an iOS 7.1 guide) matched the Security section at 0.575, while a
correct answer for Airplane Mode scored 0.586. No threshold separates them; an
LLM reading the passages can.
 
**Why citations come from metadata:** page numbers are never taken from the
model's text. The model cites passage numbers; the code maps them to the stored
`pages` and `heading_path`, and ignores numbers that don't exist. A fabricated
page number is therefore impossible.
 
**Multi-turn memory:** a LangGraph checkpointer stores each conversation's
messages under its Chainlit session id. Each browser tab is a separate
conversation. Only the last 6 messages are sent to the model, which keeps
prompts bounded. Per-turn data (chunks, sources, retry count) is reset at the
start of every turn so nothing leaks between questions.
 
---
 
## Ingestion and chunking decisions
 
Ingestion is run once by the maintainer (the evaluator does not need to run it):
 
```bash
uv sync
uv run python -m scripts.ingest
```
 
### Loading (`chatbot/ingestion/loader.py`)
 
The PDF has a clean text layer (no OCR needed) but **no bookmarks**, so section
structure is recovered from font sizes, found by inspecting the PDF:
 
| Element | Detection | Treatment |
|---|---|---|
| Chapter title | 20 pt | becomes `chapter` |
| Section heading | 14 pt | becomes `section` |
| Subsection heading | 12 pt | becomes `subsection` |
| Chapter number | 55 pt | dropped |
| Footer | position, y ≥ 720 pt | dropped (size alone is unreliable: tables also use 8.5 pt) |
| Labels drawn on screenshots | Helvetica font | dropped (fragmented, out of order) |
| Cover, table of contents, legal page | pages 1–7 and 162 | excluded |
 
**PyMuPDF** was chosen over plain-text loaders because it exposes font size
and position for each text span. Blocks are sorted into reading order, the
current section is **carried across page breaks**, and a new chapter resets
the section. Page numbers are converted from PyMuPDF's 0-based index to the
printed 1-based page numbers (they match in this PDF). Output: 1,840 paragraphs.
 
### Chunking (`chatbot/ingestion/chunking.py`)
 
**Structure-aware chunking with a size cap**, chosen from measured section
lengths (median 700 characters, but up to 28,000 for VoiceOver):
 
1. **Sections are hard boundaries:** a chunk never mixes two sections, so each
   chunk is one topic with one section to cite.
2. **1,500-character cap** (≈375 tokens). This keeps **81%** of sections whole
   and never cuts a paragraph (the longest is 811 characters). Longer sections
   are split by packing whole paragraphs, keeping subsections together.
3. **One-paragraph overlap**, only when a section is split, so an introduction
   stays attached to its list and consecutive steps stay together. No
   character-level overlap is needed because nothing is cut mid-sentence.
4. **Heading path prepended** to every chunk ("Basics > Travel with iPhone"),
   so short bullets and later pieces of a split section keep their context in
   the embedding.
Rejected alternatives: fixed-size and sentence splitting (cut procedures and
mix topics), page-based (sections cross pages), semantic chunking (re-guesses
boundaries the headings already give, at extra cost), LLM-written chunks
(generated text would conflict with grounding).
 
Result: **320 chunks** (median 850 characters, max 1,570 including the heading),
70 of which span two pages.
 
### Metadata stored per chunk
 
| Field | Example | Purpose |
|---|---|---|
| `pages` | `[39, 40]` | Every page the chunk touches (citations show "pp. 39–40") |
| `page_start`, `page_end` | `39`, `40` | Easy display |
| `chapter`, `section`, `subsection` | `Basics`, `Charge and monitor the battery`, `""` | Section citation |
| `heading_path` | `Basics > Charge and monitor the battery` | Display and context |
| `source` | `iphone_user_guide.pdf` | Document name |
| `chunk_index` | `64` | Stable ordering and deterministic point IDs |
 
### Indexing (`chatbot/ingestion/indexing.py`)
 
The collection is **recreated on every run** (no duplicates or leftovers), uses
**cosine** distance, and uploads in batches with deterministic point IDs. The
script verifies that the stored count equals the chunk count. The vector size
is read from the model rather than hardcoded.
 
---
 
## Model choices
 
| Role | Model | Why |
|---|---|---|
| Embeddings | `text-embedding-3-small` (OpenAI, 1,536 dimensions) | Strong enough for 320 chunks of plain English; fast and cheap; hosted, so no model weights in the image; same API key as the chat model. |
| Chat | `gpt-6-luna` (OpenAI), reasoning effort `low` | OpenAI's efficient tier for high-volume, focused tasks; four short LLM calls run per question, so latency and cost matter more than deep reasoning. Supports structured output, used by the analysis and grading steps. |
 
**Consistency:** ingestion and the app both build the embedding model through
the same function, and the Qdrant collection name includes the model name
(`iphone_guide__openai-text-embedding-3-small`). Changing `EMBEDDING_MODEL`
makes the app look for a different collection and fail with a clear message
until ingestion is re-run, instead of silently comparing incompatible vectors.
 
**Rejected:** local embedding models (PyTorch and weights would make the image
large and slow to start); Gemini's free tier (rate limits and reported quota
errors were a risk during evaluation).
 
**Limitations:** both models are hosted by OpenAI, so the app needs network
access and a funded API key. LLM decisions (grading, intent) can vary between
runs.
 
---
 
## Performance
 
Measured locally: about **6–8 seconds** for a normal question (first tokens
appear sooner, since the answer is streamed) and about **8–9 seconds** for the
worst case (nothing relevant → rewrite → second search → refusal).
 
---
 
## Known limitations
 
- **Inline icons are lost.** The guide shows some buttons as small images inside
  sentences ("…then tap ✈."). Text extraction drops them, so a few answers read
  "then tap ." The surrounding text and citations are still correct.
- **Figure labels are not indexed** (e.g. the labelled iPhone diagram on page 8),
  so questions about the physical position of parts get limited answers.
- **Layout assumptions:** font-size heading detection and the single-column
  reading order are specific to this PDF. Another document would need its
  thresholds re-measured (they are configurable in `LoaderConfig`).
- **The guide covers iOS 7.1 only.** Features from later iPhones (Face ID,
  USB-C, …) are correctly reported as not covered.
- **Conversation memory is in-process:** it resets when the container restarts.
- **Qdrant client pin:** `langchain-qdrant` requires `qdrant-client<1.16`, while
  Qdrant Cloud runs a newer server. The client's version check is disabled after
  verifying that every operation used (create, upsert, search, count) works.
- **Free-tier index:** Qdrant Cloud suspends free clusters after a period of
  inactivity. If the app reports that the index is unavailable, the cluster
  needs reactivating in the Qdrant console.
---
 
## Development
 
```bash
uv sync                                   # install dependencies (pinned in uv.lock)
uv run chainlit run app.py -w             # run locally with auto-reload
uv run python -m scripts.ingest           # rebuild the index
uv run ruff check . && uv run ruff format .
```
 
Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).
 