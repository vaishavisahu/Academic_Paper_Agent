# Academic Paper Agent

Lesson-style build: ingest an academic PDF, generate a structured digest, and chat with a ReAct agent grounded in the paper (page citations only).

## Setup (Lesson 0)

```bash
cd Academic_Paper_Agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
```

## Lesson 1 — Config + budgets

**Goal:** One place for models, API keys, and hard caps so later lessons do not scatter magic numbers.

**Concept — index-time vs query-time:**

| Phase | When | What uses config |
|-------|------|------------------|
| Index-time | Once per PDF (ingest, embed, digest) | Embedding model, digest temperature |
| Query-time | Every chat turn | Chat model, retrieval `k`, evidence token cap, ReAct iteration limit |

**Try it:**

```bash
python -c "from app.config import get_settings, ensure_data_dirs; ensure_data_dirs(); s=get_settings(); print(s.chat_model, s.max_evidence_tokens, s.retrieval_k)"
```

You should see something like: `gpt-4o-mini 4000 4`.

## Lesson 2 — Ingestion (Docling → Chroma)

**Goal:** Turn a PDF into searchable chunks with `source`, `page`, and `section` metadata.

**Flow:**

1. **Docling** parses structure and emits chunks (preferred).
2. On failure → **PyPDF** per-page text.
3. Oversized chunks are split with `RecursiveCharacterTextSplitter`.
4. Embeddings go to **Chroma** at `data/indexes/{paper_id}/`.

**Try it** (use any academic PDF on your machine):

```bash
python -m app.ingest /path/to/your/paper.pdf
```

Example output:

```json
{
  "paper_id": "attention_is_all_you_need",
  "chunk_count": 42,
  "parser": "docling",
  "index_dir": ".../data/indexes/attention_is_all_you_need"
}
```

Re-run with `--force` to rebuild the index.

**Notes:**

- The **first** Docling run downloads layout/OCR models (can take a few minutes).
- On **macOS**, Docling defaults to **CPU** to avoid known MPS bugs; PyPDF is still used if Docling fails.

**Checkpoint:** Open `data/indexes/<paper_id>/manifest.json` — does `parser` say `docling` or `pypdf`? Why might PyPDF be used?

## Lesson 5 — Structured digest (map-reduce)

**Goal:** One-time IMRaD digest (JSON + markdown). High-level overview only — factual Q&A still uses retrieval later.

**Prerequisite:** Paper must be ingested first (`paper_id` from manifest).

```bash
python -m app.summarize science_article_2
```

Outputs:

- `data/digests/science_article_2.json`
- `data/digests/science_article_2.md`

Sections: **Abstract** (1–5), **Methods** (3–8), **Results** (3–10), **Discussion** (3–8). Bullets include **(p. N)** and *(inferred)* when needed.

## Lesson 8 — Streamlit UI

**Goal:** Web app with sidebar upload, Digest tab, and Chat tab.

```bash
chmod +x run_ui.sh   # once
./run_ui.sh
```

Then open the link (usually http://localhost:8501) in your browser.

`run_ui.sh` sets `PYTHONPATH` to the project root so `from app...` imports work (plain `streamlit run` can fail with `No module named 'app'`).

**Flow:**

1. Sidebar → **Upload PDF** → click **Ingest** (first time ~2 min while Docling runs)
2. Sidebar → click **Digest** (generates Abstract/Methods/Results/Discussion)
3. **Chat tab** → ask questions, get **(p. N)** cited answers
4. **Digest tab** → view structured overview

Re-check **Re-index** or **Regenerate** to force a rebuild.

## Lesson 7 — ReAct agent + tools

**Goal:** Multi-step agent that searches the paper, compresses evidence, and asks clarifying questions — then writes cited answers.

```bash
# One-shot question
python -m app.cli chat science_article_2 -q "What did experiment 1 find about color vs grayscale?"

# Interactive REPL
python -m app.cli chat science_article_2

# Explain a concept (same tools, different system prompt)
python -m app.cli chat science_article_2 --explain "G2C model" -q "How does the paper define the G2C training regimen?"
```

Tools (max **2** `search_paper` calls per user message):

| Tool | Purpose |
|------|---------|
| `search_paper` | Gated retrieval from Lesson 6 |
| `compress_evidence` | Shrink long excerpts to fit token budget |
| `ask_clarification` | One follow-up when evidence is weak or ambiguous |

**Note:** Re-ingest with `--force` if you want `chunk_id` in chunk metadata (helps `compress_evidence`); older indexes still work via content matching.

## Lesson 6 — Retrieval layer

**Goal:** Smarter search than raw similarity — MMR diversity, score threshold, rewrite, multi-query.

```bash
# Gated path (MMR → rewrite → multi-query if still weak)
python -m app.retrieval science_article_2 "What were the main experimental results?"

# Optional section filter
python -m app.retrieval science_article_2 "How were participants tested?" --section Methods

# Compare strategies
python -m app.retrieval science_article_2 "your question" --strategy mmr
python -m app.retrieval science_article_2 "your question" --strategy rewrite
```

`weak: true` in JSON means scores fell below `RETRIEVAL_SCORE_THRESHOLD` (default `0.35`) — the agent should ask a clarifying question instead of guessing.

## Lessons (plan)

1. Config + budgets ✓
2–4. Ingestion (parse, chunk, embed, Chroma) ✓
5. Structured digest ✓
6. Retrieval layer ✓
7. ReAct agent + tools ✓
8. Streamlit UI ✓
9. CLI (partial — `app/cli.py` has ingest / summarize / chat)
9. CLI (partial — `app/cli.py` has ingest / summarize / chat)
