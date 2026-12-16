# Cognitive Routing & RAG — FAISS edition

> **Stack:** Python 3.10–3.12 · FastAPI · LangChain / LangGraph · **FAISS (`IndexFlatIP`)** · all-MiniLM-L6-v2 on ONNX Runtime · Wikipedia + DuckDuckGo retrieval · Groq (Llama) or OpenRouter

An any-topic Q&A assistant with a visible pipeline, built around a **FAISS** vector index. Each question is safety-checked, routed to a persona by cosine similarity, grounded in sources, and answered with numbered citations. Questions that no persona matches go to a neutral assistant.

> **Deployment note:** this edition installs to about **511 MB** (424 MB packages + 87 MB model), which is over Vercel's 500 MB function limit. Run it locally, on a server, in Docker, or on a host without that limit. For Vercel use the NumPy edition (`README.vercel-numpy.md`), which gives the same routing results at about 369 MB.

---

## What it can do

| Capability | How it works |
|---|---|
| **Answer any topic** | Each question also searches **Wikipedia** and **DuckDuckGo** in parallel (4 s cap) and cites results as `[1]`, `[2]` with links. |
| **Persona routing (FAISS)** | The prompt is embedded (384-dim, L2-normalised) and searched in a `faiss.IndexFlatIP` of 3 persona vectors; inner product equals cosine similarity for unit vectors. A persona answers if its score ≥ threshold (default 0.30). Personas: Tech Maximalist, Doomer / Skeptic, Finance Bro. |
| **Neutral assistant** | If no persona matches, a plain "Assistant" answers, cites sources, and marks general knowledge as *"Not from the sources:"*. Also selectable manually. |
| **Local knowledge base** | 15 built-in passages in a second FAISS index (top-k 4, minimum cosine 0.20). |
| **Prompt-injection check** | A regex heuristic (Phase 3) flags phrases like "ignore all previous instructions"; the answer step is told to ignore them. |
| **Chat memory** | The last 6 turns are sent with each request. |
| **LLM failover** | If the first provider fails (for example OpenRouter's free models returning HTTP 429), the next configured provider (Groq) answers automatically. |
| **Works without an LLM** | With no key, or if the LLM call fails, you get the most relevant source sentences, quoted and cited. |
| **Transparent trace** | A side panel shows every step with scores and timings. |
| **Voice** | Microphone input and spoken answers (browser features). |
| **Original assignment CLI** | `python main.py` runs Phase 1 (router), Phase 2 (LangGraph content engine), Phase 3 (combat engine with RAG and injection defence). |

---

## Architecture

```
prompt → 1. injection check (regex)
       → 2. embed (ONNX MiniLM) → FAISS search over 3 personas → persona OR neutral
       → 3. FAISS search over 15 passages  +  Wikipedia/DuckDuckGo (parallel, 4 s cap)
       → 4. LLM answer grounded in numbered sources (or extractive fallback)
```

- **Phase 1 — `phase1_router.py`:** builds the persona index; `route_post_to_bots` returns bots above the threshold. MiniLM similarities typically sit in 0.20–0.60, so 0.30 is the default (the assignment's 0.85 suits OpenAI ada-002 embeddings).
- **Phase 2 — `phase2_content_engine.py`:** LangGraph state machine (decide search → mock search tool → draft JSON post ≤ 280 chars).
- **Phase 3 — `phase3_combat_engine.py`:** builds a full thread context for RAG and defends against prompt injection.
- **Web UI — `app.py`, `pipeline.py`, `ui/index.html`:** the pipeline above, with streaming and a trace view.
- **`embedder.py`:** ONNX Runtime embeddings (no PyTorch) using the model in `models/`.
- **`engine_data.py`:** mock news data plus the Wikipedia/DuckDuckGo search helpers.

---

## Run locally

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt     # includes faiss-cpu and ddgs
cp .env.example .env                # then add your key
python -m uvicorn app:app --port 8000
```

Open http://127.0.0.1:8000. `GET /api/health` should list `"web_search": true`.

CLI demo: `python main.py` (all phases), `python main.py 1` (Phase 1 only, no LLM key needed).

### Environment variables

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Groq key (`gsk_…`). Default model `llama-3.1-8b-instant`. |
| `GROQ_MODEL` | Optional: another Groq chat model. |
| `OPENROUTER_API_KEY` | OpenRouter key (`sk-or-…`). Tried first by default; set `LLM_PROVIDER=groq` to prefer Groq. |
| `OPENROUTER_MODEL` | Optional: OpenRouter model id. |
| `LLM_PROVIDER` | `groq` or `openrouter`: which provider to try first. Any other configured provider is the automatic fallback. |
| `LLM_TIMEOUT_S` | Hard cap on the LLM step (default 8 s). |
| `WEB_SEARCH` | `0` turns web search off for the whole server. |
| `WEB_TIMEOUT_S` | Max wait for web results (default 4 s). |

---

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | The web UI |
| GET | `/api/health` | Embeddings / LLM / web-search status |
| GET | `/api/knowledge` | The 15 built-in passages |
| GET | `/api/personas` | The 3 personas |
| POST | `/api/ask` | One-shot answer + full trace |
| POST | `/api/ask/stream` | Server-sent events: trace first, then the answer |

`POST` body: `prompt` (required), `bot` (`auto`, `neutral`, or a persona id), `threshold`, `top_k`, `min_context_score`, `history`, `web`.

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Expected: **90 passed, 1 skipped**. The network is stubbed (`WEB_SEARCH=0` in `tests/conftest.py`; `tests/test_web.py` stubs the search).

---

## Size breakdown (why this isn't Vercel-ready)

| Component | Installed size |
|---|---|
| `faiss-cpu` | ~111 MB |
| `sympy` + `mpmath` (pulled in by ONNX Runtime) | ~79 MB |
| `onnxruntime` | ~53 MB |
| `numpy` (+ libs) | ~76 MB |
| `ddgs` (`primp`, `lxml`) | ~29 MB |
| Other packages | ~76 MB |
| **Packages total** | **~424 MB** |
| Embedding model (`models/`) | ~87 MB |
| **Total** | **~511 MB** |

To deploy this edition on Vercel anyway, remove `faiss-cpu` and `ddgs` from `requirements.txt` and add `vindex.py` (the NumPy fallback from the Vercel edition).

---

## Known limitations

- **Answer quality** depends on the LLM and on what Wikipedia/DuckDuckGo return. Check the cited sources.
- **DuckDuckGo text search** can be rate-limited from cloud IPs; Wikipedia is the dependable source.
- **Token streaming** works with OpenRouter; Groq answers arrive all at once.
- **Injection detection** is a regex heuristic: it misses paraphrases and other languages.
- The 3 personas cover only tech, finance and skepticism; other topics use the neutral assistant.
- Free LLM tiers have rate limits; on failure the app falls back to cited source sentences and shows the error in the trace.
