# rag-quiz-gen — Dev Log & Learnings

---

## Qdrant Cloud Setup Gotchas

- `client.search()` was removed in `qdrant-client >= 1.16`. The replacement is `client.query_points()`. Spent time on a confusing `AttributeError` before finding the changelog entry.
- The Qdrant Cloud URL must include the full `https://` scheme. Passing just the hostname causes a silent connection failure with a misleading timeout error.
- Qdrant free-tier clusters spin down after inactivity. The first request after spin-up can take 5–10 seconds — this is normal; just increase the `timeout=60` on the client if you see timeout errors on cold start.
- Auth is just `api_key=` on the `QdrantClient` constructor. Nothing else needed — no headers, no token exchange.

---

## LLM Output Failure Modes Observed

- **Markdown-fenced JSON** (`\`\`\`json ... \`\`\``): The most common failure despite explicit "do not use code fences" in the prompt. Handled by `clean_and_parse_json()` which strips the fence before parsing.
- **Trailing prose after the JSON object**: Gemini sometimes appends a line like `"Hope this helps!"` after the closing `}`. This breaks `json.loads()`. Addressed in the corrective retry prompt.
- **Wrong `correct_index` type**: Occasionally returns `"correct_index": "0"` (string) instead of `"correct_index": 0` (int). Pydantic catches this as a `ValidationError`; the corrective prompt calls it out explicitly.
- **Fewer than 4 options**: Rare, but happens when the context is thin. Pydantic's `min_length=4` catches it.

---

## Retry Prompt Strategy

The corrective prompt that worked most reliably includes three things:
1. The exact `ValidationError` or `json.JSONDecodeError` message (verbatim — don't paraphrase it)
2. The full previous response (so the model can see exactly what it got wrong)
3. The schema block repeated again (don't assume the model still has it in context)

Generic "please try again" prompts got the same failure ~50% of the time. Error-aware prompts recovered on the second attempt in every observed case.

---

## Key Learnings for Capstone

- **Pydantic before the prompt** — define your output contract in code first. The schema becomes both your validation logic and the spec you paste into the prompt.
- **Topic-based retrieval is retrieval-for-generation** — embedding a topic phrase works well for pulling thematically relevant chunks even when there's no explicit question.
- **Always print raw LLM output during development** — you can't improve what you can't see. The retry loop logs every raw response; don't remove that in the capstone.
- **Batch upserts to Qdrant** — uploading vectors in batches of 100 is noticeably faster and avoids payload size limits on larger documents.
- **Collection strategy for the capstone** — wiping and re-creating the collection on each ingest is fine for a single-doc tool, but the capstone will need a namespace or filter strategy to support multiple documents in one collection.

---

## Misc

- Tested on: `Ahmedabad - Wikipedia.pdf` (62 pages, 412 chunks) and `Gujarat State Road Transport Corporation - Wikipedia.pdf` (10 pages, ~38 chunks)
- `quiz_output.json` is overwritten on each generation run — if you want to keep results, rename the file or use the `--output` flag with a versioned filename.
