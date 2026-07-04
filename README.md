# 🧠 rag-quiz-gen

A CLI tool that ingests a PDF into Qdrant Cloud, then generates validated multiple-choice quiz questions from any topic in that document — with Pydantic schema enforcement and automatic corrective retries when the LLM misbehaves.

```
Parse → Chunk → Embed → Qdrant Cloud → Retrieve → Generate → Validate → Retry
```

---

## What This Is

A focused implementation of **structured output generation over a hosted vector database**. You point it at a PDF, define topics, and it produces well-formed MCQ JSON — even when the LLM initially returns malformed output.

**Key features:**

- 📥 Ingests any PDF into **Qdrant Cloud** (free tier) via a single CLI flag
- 🔍 Topic-based retrieval: retrieve chunks *by topic* instead of a user question
- 📋 Strict **Pydantic-validated** MCQ schema: question, 4 options, correct index, explanation
- 🔄 Automatic **corrective retry loop** (up to 3 attempts) with error-aware re-prompting
- 🪵 Raw LLM response printed on every attempt — see exactly what failure modes look like
- 💾 Outputs a clean `quiz_output.json` you can inspect or feed into other tooling

---

## Tech Stack

| Component | Library | Notes |
|---|---|---|
| PDF Parsing | `pypdf` | Extracts text page-by-page with whitespace normalisation |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Runs locally, 384-dim, no API key needed |
| Vector Store | `qdrant-client` | Hosted Qdrant Cloud collection (cosine similarity) |
| Schema Validation | `pydantic` | MCQ contract: 4 options, 0-based correct index, explanation |
| Generation | `google-genai` (Gemini 2.5 Flash) | Prompted for raw JSON output only |

---

## Project Structure

```
rag-quiz-gen/
├── quiz_gen.py          # Full pipeline: ingest, retrieve, generate, validate
├── requirements.txt     # Python dependencies
├── .env.example         # Credential template — copy to .env
├── quiz_output.json     # Auto-created: generated quiz questions
└── NOTES.md             # Dev log: failure modes seen, retry prompts, Qdrant gotchas
```

---

## Setup

### 1. Navigate into the project

```bash
cd rag-quiz-gen
```

### 2. Create and activate a virtual environment

> **macOS note:** System-wide `pip install` fails on modern macOS. Always use a venv.

```bash
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure credentials

```bash
cp .env.example .env
```

Fill in `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here

QDRANT_URL=https://xxxx.us-east4-0.gcp.cloud.qdrant.io
QDRANT_API_KEY=your_qdrant_api_key_here
QDRANT_COLLECTION=quiz_gen
```

- **Gemini API key:** [aistudio.google.com/apikey](https://aistudio.google.com/apikey) (free tier)
- **Qdrant Cloud:** [cloud.qdrant.io](https://cloud.qdrant.io) — create a free cluster, then grab the URL and API key from the cluster dashboard

---

## Usage

### Step 1 — Ingest a PDF

Run ingestion once per document. This parses, chunks, embeds, and uploads everything to Qdrant Cloud.

```bash
python quiz_gen.py --ingest --pdf "your_document.pdf"
```

### Step 2 — Generate quiz questions

Pass one or more topics. The tool retrieves relevant chunks from Qdrant Cloud and calls Gemini to generate a validated MCQ per topic.

```bash
python quiz_gen.py --topics "UNESCO World Heritage" "Sabarmati River" "cotton textile industry"
```

### Step 3 — Ingest and generate in one command

```bash
python quiz_gen.py --ingest --pdf "your_document.pdf" --topics "topic one" "topic two"
```

### Retrieval-only checkpoint (no LLM call)

Useful for verifying that your Qdrant collection is returning sensible chunks before generation:

```bash
python quiz_gen.py --retrieve-only "UNESCO World Heritage"
```

### All CLI flags

```
--pdf <path>          Path to the PDF file (required when using --ingest)
--ingest              Parse, chunk, embed, and upload the PDF to Qdrant Cloud
--topics <t1> <t2>…   One or more topics to generate MCQs for
--top-k <n>           Chunks retrieved per topic (default: 4)
--output <file>       Output JSON filename (default: quiz_output.json)
--retrieve-only <q>   Run retrieval only for a query; print chunks without generating
```

---

### Example run

```
[1/5] Parsing PDF: Ahmedabad - Wikipedia.pdf
      → Extracted 62 pages with text

[2/5] Chunking text (size=400 words, overlap=50 words)
      → Created 412 chunks across 62 pages

[3/5] Loading embedding model: all-MiniLM-L6-v2
      Connecting to Qdrant Cloud at https://xxxx.us-east4-0.gcp.cloud.qdrant.io
      Re-creating collection: 'quiz_gen'
      Embedding 412 chunks...
      Uploading vectors to Qdrant Cloud...
      → Successfully stored 412 vectors in Qdrant Cloud collection 'quiz_gen'

[Retrieval] Querying Qdrant Cloud for topic: 'UNESCO World Heritage'
      → Retrieved 4 matching chunks

[Generation] Requesting MCQ for topic 'UNESCO World Heritage' (Attempt 1/3)...

--- [Raw LLM Response - Attempt 1] ---
{"question": "...", "options": [...], "correct_index": 0, "explanation": "..."}
------------------------------------------
✅ Success: MCQ generated successfully on attempt 1!

🎉 Generated 1 MCQs. Saved to 'quiz_output.json'.
```

---

### Example output (`quiz_output.json`)

```json
[
  {
    "question": "When was the historic city of Ahmedabad declared a UNESCO World Heritage Site?",
    "options": [
      "July 2017",
      "2011",
      "2015",
      "July 2022"
    ],
    "correct_index": 0,
    "explanation": "The context states: 'In July 2017, the historic city of Ahmedabad, or Old Ahmedabad, was declared a UNESCO World Heritage Site.'"
  }
]
```

---

## How It Works

```
┌─────────┐    ┌─────────┐    ┌──────────────────────┐    ┌──────────┐    ┌──────────────────┐
│  Parse  │───▶│  Chunk  │───▶│   Embed + Upload     │───▶│ Retrieve │───▶│ Generate+Validate│
│ (pypdf) │    │ 400w/50w│    │ (MiniLM + Qdrant)    │    │ by topic │    │ (Gemini+Pydantic)│
└─────────┘    └─────────┘    └──────────────────────┘    └──────────┘    └──────────────────┘
```

| Step | What happens |
|---|---|
| **Parse** | `pypdf` reads the PDF page-by-page; whitespace is normalised |
| **Chunk** | Text is split into 400-word windows with 50-word overlap |
| **Embed** | Each chunk is vectorised with `all-MiniLM-L6-v2` (384-dim, local) |
| **Store** | Vectors + text + page metadata are upserted into a Qdrant Cloud collection (cosine space) |
| **Retrieve** | The *topic* is embedded and the top-k most similar chunks are fetched |
| **Generate** | A strict prompt instructs Gemini to return raw JSON only — no markdown, no prose |
| **Validate** | Pydantic parses the response against `MCQQuestion`; any failure triggers a corrective retry |

### Corrective Retry Loop

```
Attempt 1 → Raw LLM response → JSON parse → Pydantic validate → ✅ done
                                                               ↓ ❌ fail
Attempt 2 → Corrective prompt (includes error + previous response) → …
                                                               ↓ ❌ fail
Attempt 3 → Final attempt → ✅ done  or  🚫 skip topic
```

The corrective prompt includes the exact validation error and the previous malformed response, so the model has full context to self-correct.

---

## MCQ Schema

Defined via Pydantic in `quiz_gen.py`:

| Field | Type | Constraint |
|---|---|---|
| `question` | `str` | MCQ text, derived from document context |
| `options` | `List[str]` | Exactly 4 options |
| `correct_index` | `int` | 0-based index, range 0–3 |
| `explanation` | `str` | Why the correct option is right, citing the context |

---

## Configuration Reference

All tuning constants live at the top of `quiz_gen.py`:

| Constant | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | `400` | Target words per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap words between adjacent chunks |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local sentence-transformers model |
| `DEFAULT_COLLECTION` | `quiz_gen` | Qdrant collection name (overridable via `.env`) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model used for generation |

Environment variables (`.env`):

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini API key |
| `QDRANT_URL` | Qdrant Cloud cluster URL |
| `QDRANT_API_KEY` | Qdrant Cloud API key |
| `QDRANT_COLLECTION` | Collection name (overrides `DEFAULT_COLLECTION`) |

---

## Known Gotchas

### 1. `client.search()` removed in qdrant-client ≥ 1.16
The `search()` method was dropped. This project uses `query_points()` throughout — don't downgrade the client to get `search()` back.

### 2. Embeddings must be `.tolist()` before uploading
`SentenceTransformer.encode()` returns a NumPy array. Qdrant expects a plain Python list of floats. Call `.tolist()` (or check `isinstance`) before passing to `PointStruct`.

### 3. Collection is wiped on every `--ingest`
`embed_and_store_qdrant()` calls `delete_collection()` then `create_collection()` for a clean slate. If you want to append to an existing collection, remove those two lines.

### 4. LLM wraps JSON in markdown fences despite instructions
Even with explicit `do not use \`\`\`json` instructions, Gemini occasionally wraps its response. `clean_and_parse_json()` strips the fence before parsing, so this is handled automatically.

### 5. Pydantic `min_length`/`max_length` on lists (Pydantic v2)
In Pydantic v2, list length constraints use `min_length`/`max_length` as `Field` kwargs, not `min_items`/`max_items`. The schema here uses the correct v2 syntax.

---

## Key Takeaways

1. **Retrieval-for-generation ≠ retrieval-for-Q&A** — instead of embedding a user question, you embed a *topic* to pull the most relevant context for generation.
2. **Define the schema first** — writing the Pydantic model before the prompt forces you to be explicit about what "valid" means; it also gives you a clear error message for the retry prompt.
3. **Show raw LLM output** — printing the response before validation is the fastest way to understand actual failure modes (fenced JSON, extra prose, wrong field names).
4. **Corrective prompts need the error** — a retry prompt that includes the exact `ValidationError` message and the previous response converges far faster than a generic "try again."
5. **Qdrant Cloud ≈ local Qdrant, just with auth** — the client API is identical; the only difference is `url=` + `api_key=` instead of `host=`.
