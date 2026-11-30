# Airline Policy Assistant

## Overview

A small question-answering service for an airline's passenger policy. A passenger types a
question (e.g. "How much checked baggage am I allowed?") and gets an answer based **only** on the
policy PDF, together with the page numbers and snippets it came from. If the policy doesn't
cover the question, the assistant says so instead of guessing.

This is a Retrieval-Augmented Generation (RAG) app: FastAPI backend, a single-page HTML
frontend, Chroma vector store, local sentence-transformers embeddings, and Google Gemini as the LLM.

## Architecture

```
Offline (python -m scripts.ingest)
  data/*.pdf -> load_documents (1 doc per page, 1-indexed page numbers)
             -> split_documents (RecursiveCharacterTextSplitter, 800 chars / 100 overlap)
             -> build_vectorstore (all-MiniLM-L6-v2 embeddings -> Chroma on disk, wipe & rebuild)

Online (POST /ask)
  question -> retrieve (top-k by cosine distance, drop anything above MAX_DISTANCE)
           -> nothing relevant? return "not covered" (the LLM is never called)
           -> otherwise Gemini answers from ONLY the retrieved excerpts
           -> response: { answer, sources: [{ page, snippet }] }
```

| Path | Purpose |
| --- | --- |
| `app/main.py` | FastAPI app: `/`, `/health`, `/ask`, CORS, rate limiting, error handlers |
| `app/rag.py` | The RAG pipeline (load, split, embed, retrieve, generate) |
| `app/config.py` | Settings read from environment variables / `.env` |
| `app/models.py` | Request and response models |
| `scripts/ingest.py` | Builds the vector store from `data/` |
| `scripts/check_llm.py` | Manual check that your LLM key works (one live API call) |
| `static/index.html` | The web UI |
| `tests/` | Offline tests (no network, no model downloads, no API quota) |

## Setup

Requires Python 3.11+.

```powershell
# 1. Create a virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

# 2. Configure
copy .env.example .env      # then edit .env: set LLM_PROVIDER, LLM_MODEL, LLM_API_KEY
#    e.g. LLM_PROVIDER=google and a valid Gemini model name from Google's model list

# 3. Add the policy PDF(s) to data/

# 4. Build the vector store (the first run downloads the embedding model)
.venv\Scripts\python -m scripts.ingest

# 5. Run the app, then open http://localhost:8080
.venv\Scripts\python -m uvicorn app.main:app --port 8080
```

Re-run step 4 whenever the PDFs change; it wipes and rebuilds the store.

Other commands:

```powershell
.venv\Scripts\python -m pytest -q            # run the tests (fully offline)
.venv\Scripts\python -m scripts.check_llm    # verify the LLM key/model (uses quota)
```

Docker: `docker build -t airline-policy-assistant .`. The image does not contain the vector store.
Run ingest inside the container, or mount a volume at `/app/chroma_db`, and pass the settings as
environment variables.

Tuning: `CHUNK_SIZE`, `CHUNK_OVERLAP` and `TOP_K` are in `.env`. `MAX_DISTANCE` (how close a chunk
must be to count as relevant; lower is stricter) is a constant at the top of `app/rag.py`.

## Security

- **Secrets:** the API key lives only in `.env` (gitignored) and is held as a `SecretStr`.
  `.env.example` contains no real values.
- **Input validation:** questions must be 3-500 characters after stripping whitespace; unknown
  fields are rejected.
- **Prompt injection:** the rules are in a system message; the retrieved text and the question are
  fenced in tags, declared to be untrusted data, and have their closing tags stripped so they
  can't break out of the fence. This reduces the risk but cannot eliminate it.
- **No guessing:** if retrieval finds nothing close enough, the LLM is not called at all.
- **Output safety:** the UI renders answers with `textContent`, never `innerHTML`.
- **Errors:** clients get generic messages; details go to server logs only. API docs endpoints are disabled.
- **Abuse controls:** per-IP rate limiting (`RATE_LIMIT`, default 10/minute) and a CORS allowlist
  (`ALLOWED_ORIGINS`; empty means no cross-origin access).
- **Container:** runs as a non-root user.
- **Behind a proxy:** rate limiting keys on the client IP, which will be the proxy's address unless
  uvicorn is run with `--proxy-headers` and trusted `--forwarded-
