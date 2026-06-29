# Week 1 — Foundations and a fast win

By the end of this week you will have: Claude calling a tool you defined, a working understanding of embeddings (built from scratch), and a small RAG CLI answering questions over local documents. This is the scaffold every later project reuses.

The only credential you need this week is an **Anthropic API key**. Embeddings run locally and free.

---

## Setup (about 15 minutes)

**1. Install uv** (a fast Python package manager):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. From this folder, create the environment and install dependencies:**

```bash
uv sync
```

The first `uv sync` and the first script run will download a small embedding model (~90 MB). After that it is cached.

**3. Get an Anthropic API key** at <https://console.anthropic.com> under API keys, then:

```bash
cp .env.example .env
# open .env and paste your real key
```

You are ready.

---

## The three scripts, in order

Each one teaches a single idea and is heavily commented. Run them, then read them, then change something and run again.

### `01_tool_use.py` — how Claude calls a tool

```bash
uv run 01_tool_use.py
```

The lesson is the loop: you define a tool, the model decides when to call it, you run it and feed the result back, the model continues. This exact pattern becomes the text-to-SQL agent in Project 2, where the tool is "run this SQL".

**Stretch:** add a second tool (for example `get_demand_forecast`) and ask a question that needs both.

### `02_semantic_search.py` — embeddings from scratch

```bash
uv run 02_semantic_search.py
```

Proves that semantic search is just nearest vectors. Text becomes a vector, similar meanings sit close together, and ranking is a dot product plus an argsort. No vector database yet, on purpose. Once this clicks, a vector DB is only a faster, persistent version of these few lines.

**Stretch:** add your own sentences to `DOCS` and watch which ones a query pulls back.

### `03_rag_cli.py` — the deliverable

```bash
uv run 03_rag_cli.py
```

A full retrieval-augmented pipeline: load the docs in `./docs`, chunk them, embed them, store them in Chroma, then for each question retrieve the nearest chunks and have Claude answer using only those, with citations. Try:

- "What can I use to cover evening demand peaks?"
- "Which sources are dispatchable and why does that matter?"
- "What is the round-trip efficiency of pumped storage?"
- Then ask something the docs do not cover and confirm it declines.

**Stretch:** swap in your own `.txt` files (this previews choosing your Project 1 corpus).

---

## Suggested day-by-day (~10–12 hours)

| Session | Focus | Outcome |
|---|---|---|
| 1 (2h) | Setup + `01_tool_use.py` | Claude calling a tool, loop understood |
| 2 (2h) | `02_semantic_search.py` + read the SDK tool-use docs | Embeddings intuition solid |
| 3 (3h) | `03_rag_cli.py`, run and read it line by line | RAG pipeline working end to end |
| 4 (3h) | Replace the sample docs with a corpus you care about; do the stretch goals | A RAG CLI over *your* documents |

---

## What "done" looks like

- [ ] `01` runs and Claude answers using your tool, not its own guess
- [ ] You can explain, in a sentence, why normalised dot product equals cosine similarity
- [ ] `03` answers questions over the docs with citations, and declines when the answer is not present
- [ ] You have swapped in at least one document of your own
- [ ] The repo is committed to GitHub with this README

When that is ticked, you are ready for Week 2: turning this throwaway CLI into Project 1 proper, with real chunking strategies and a retrieval evaluation set.

---

## Reference

- Anthropic API and tool use: <https://docs.claude.com>
- The `sentence-transformers` model used here: `all-MiniLM-L6-v2` (fast, small, good enough to learn on)
- Chroma docs: <https://docs.trychroma.com>
