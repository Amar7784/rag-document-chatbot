# DocChat: a RAG chatbot for your documents

[![CI](https://github.com/Amar7784/rag-document-chatbot/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Amar7784/rag-document-chatbot/actions/workflows/ci.yml)

Ask questions about a set of documents and get short answers that **cite their sources**. Questions the documents don't cover are **refused** instead of answered from thin air.

Built with **FastAPI**, **FAISS** and a pluggable LLM layer (OpenAI, Claude, Ollama, or a no-key offline mode), plus a small chat UI, tests and a Dockerfile.

**Live demo:** [docchat-4nai.onrender.com](https://docchat-4nai.onrender.com). Try the sample questions or add your own file (it stays private to your browser tab). It runs on Render's free plan, so the first visit after a quiet spell can take about a minute to wake up.

![Cited answers](docs/screenshots/02-cited-answers.png)

## What it shows

- **Ingestion pipeline:** loads `.md`, `.txt` and `.pdf` files, splits them into heading-aware, overlapping chunks, embeds them and stores them in a persistent FAISS index.
- **Retrieval with citations:** the top passages are numbered, the answer cites them inline (`[1]`, `[2]`), and the API returns only the sources that were actually cited, with similarity scores and snippets.
- **Two hallucination guardrails:**
  1. If nothing in the index is similar enough to the question, the app refuses **without calling the LLM** (saves cost, blocks off-topic questions).
  2. The model is instructed to reply with a fixed refusal when the passages don't contain the answer, and the API reports that as `refused: true`.
- **Provider-agnostic design:** swap the LLM or the embedding model with one environment variable. No code changes.
- **Upload from the UI:** add a document and it's indexed straight away.
- **Production basics:** typed request/response models, clean 502s on provider errors, input limits, upload type and size checks, non-root Docker image with a health check, a public demo mode, 51 automated tests.

## Screenshots

| Ask a question | Off-topic questions are refused | Add a document, then ask about it |
|---|---|---|
| ![Home](docs/screenshots/01-home.png) | ![Refusal](docs/screenshots/03-refusal.png) | ![Upload](docs/screenshots/04-upload-and-ask.png) |

The screenshots were taken with the default zero-key setup (`LLM_PROVIDER=extractive`, `EMBEDDING_PROVIDER=tfidf`), so the answers are sentences quoted from the documents. Set an LLM provider to get written answers.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        D[Docs: md / txt / pdf] --> C[Heading-aware chunker]
        C --> E1[Embedder]
        E1 --> V[(FAISS index + chunk metadata)]
    end
    subgraph Ask
        Q[Question] --> E2[Embedder]
        E2 --> S{Top-k search}
        V --> S
        S -->|best score below threshold| R[Refuse: not in the documents]
        S -->|relevant passages| L[LLM with grounded prompt]
        L -->|model says not covered| R
        L --> A[Answer + cited sources]
    end
```

| Layer | File | Notes |
|---|---|---|
| Config | `app/config.py` | `pydantic-settings`, reads env vars or `.env` |
| Chunking | `app/chunking.py` | Splits by markdown heading, keeps list items whole, 500-char windows with 80-char overlap |
| Embeddings | `app/embeddings.py` | `tfidf` (offline), `fastembed` (local semantic), `openai` |
| Vector store | `app/vectorstore.py` | FAISS `IndexFlatIP` on normalised vectors (cosine), persisted to `data/index/` |
| Generation | `app/llm.py` | `extractive`, `openai` (and any OpenAI-compatible API), `anthropic`, `ollama` |
| Pipeline | `app/rag.py` | Retrieve, refuse or generate, parse citations |
| API + UI | `app/main.py`, `app/static/` | FastAPI app, chat page in plain HTML/CSS/JS |

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/Amar7784/rag-document-chatbot.git
cd rag-document-chatbot
python3 -m venv .venv && source .venv/bin/activate   # Windows: py -m venv .venv, then .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000 and ask a sample question. No API key or `.env` file is needed: the default `LLM_PROVIDER=extractive` runs offline, and the index is built from `data/docs/` on first start. To use a written-answer model, see [Use a real LLM](#use-a-real-llm).

### With Docker

```bash
docker compose up --build
```

Compose publishes the app on `127.0.0.1` only, so nobody else on your network can open it. To share it, set `API_TOKEN` to a random value of 32+ characters (`python3 -c "import secrets; print(secrets.token_urlsafe(32))"`) in `.env`, then change the port in `docker-compose.yml`. Outside Compose, the image refuses to start without that token unless `DEMO_MODE=true`. The page asks for the token once and remembers it in the browser.

Put your own files in `data/docs/` (it's mounted into the container) and call `POST /api/ingest`, or use **+ Add a document** in the UI.

### From the terminal

```bash
python -m app.ingest                       # rebuild the index
python -m app.cli "How do refunds work?"   # ask a question
```

## Use a real LLM

Run `cp .env.example .env`, edit `.env` and restart:

| Provider | Settings |
|---|---|
| OpenAI | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...`, `OPENAI_MODEL=gpt-4o-mini` |
| Any OpenAI-compatible API (Groq, Together, OpenRouter, LM Studio) | `LLM_PROVIDER=openai` plus `OPENAI_BASE_URL=...` and that provider's key and model |
| Claude | `LLM_PROVIDER=anthropic`, `ANTHROPIC_API_KEY=...`, `ANTHROPIC_MODEL=claude-sonnet-5-5` |
| Ollama (local, free) | `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=llama3.1` (run `ollama pull llama3.1` first) |

For better retrieval on real documents, switch to semantic embeddings:

```bash
pip install -r requirements-fastembed.txt
# .env
EMBEDDING_PROVIDER=fastembed     # or: openai
```

The index is rebuilt automatically when the embedding provider changes. Each provider has its own default refusal threshold (`tfidf` 0.10, `fastembed` 0.55, `openai` 0.30). Tune `SIMILARITY_THRESHOLD` for your documents.

## API

Interactive docs: http://localhost:8000/docs

```bash
curl -s localhost:8000/api/ask -H 'Content-Type: application/json' \
  -d '{"question": "Can I get a refund on an annual plan?"}'
```

```json
{
  "answer": "Annual plans can be refunded in full within 30 days of purchase. [1] After 30 days, annual plans are refunded pro rata for the unused full months, minus a $50 processing fee. [1] ...",
  "refused": false,
  "sources": [
    {"n": 1, "document": "refund-and-cancellation-policy.md", "section": "Refunds", "score": 0.37, "snippet": "..."}
  ],
  "top_score": 0.37,
  "latency_ms": 2
}
```

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/ask` | `{question, top_k?}` returns answer, `refused`, cited sources |
| `GET` | `/api/documents` | Indexed documents and chunk counts |
| `POST` | `/api/documents` | Upload a `.md`/`.txt`/`.pdf` (multipart `file`), then re-index |
| `POST` | `/api/ingest` | Rebuild the index from `DOCS_DIR` |
| `GET` | `/api/health` | Status, providers, index size |

Set `API_TOKEN` to require `Authorization: Bearer <token>` on every `/api/*` route except health. Changes sent by a browser from any other website get a 403, with or without a token; curl and scripts are not affected. Set `ALLOW_UPLOADS=false` to turn uploads off, or use demo mode below for a public deployment.

## Public demo mode

Set `DEMO_MODE=true` to run DocChat safely in front of strangers:

- The sample documents are shared and read-only, and `POST /api/ingest` is turned off.
- A visitor's upload goes into a private workspace tied to their browser tab (an unguessable id in the `X-DocChat-Session` header). Nobody else can see or search it, and it is deleted after `DEMO_SESSION_MINUTES` (default 60).
- Each visitor can keep up to `DEMO_MAX_UPLOADS` files (default 3); PDFs are limited to 50 pages.
- Questions are rate limited per visitor (`DEMO_ASKS_PER_MINUTE`, default 20) and overall, so a hosted LLM key can't be drained. Uploads are too (`DEMO_UPLOADS_PER_HOUR`, default 10, and six times that overall).
- Visitors are told apart by address. On Render that comes from Cloudflare; elsewhere it is the connection's own address, so behind another proxy set `CLIENT_IP_HEADER` to the header that proxy sets (for example `X-Forwarded-For`), or all visitors share one limit.
- When the demo is full, the visitor holding the most sessions loses their oldest one, so nobody can push the others out.

## Deploy a free live demo on Render

The root `Dockerfile` runs on [Render](https://render.com)'s free plan with no API key:

1. In Render, choose **New > Web Service > Public Git Repository** and paste this repo's URL.
2. Language **Docker**, instance type **Free**.
3. Add environment variables: `DEMO_MODE=true` and `MAX_UPLOAD_MB=2` (optionally `PROJECT_URL`, `AUTHOR_NAME`, `AUTHOR_URL` for the sidebar links).
4. Deploy. Render builds the image and gives you an `onrender.com` link.

Free services sleep after 15 minutes without visitors and take about a minute to wake on the next visit.

To use a real LLM, add `LLM_PROVIDER` and your key (for example `OPENAI_API_KEY` with `OPENAI_BASE_URL` for Groq) as environment variables in the Render dashboard. Keep keys there, never in the repo.

[`deploy/huggingface/`](deploy/huggingface) also has the files for a Hugging Face Docker Space (those need a paid Hugging Face plan).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The tests cover chunking, index persistence, citations pointing at the right document, both refusal paths (using a fake LLM, so no key is needed), upload validation, the API, its token and its guard against other websites, and demo mode (private uploads, expiry, rate limits, faked addresses).

## Project structure

```
app/
  config.py  chunking.py  embeddings.py  vectorstore.py  llm.py  rag.py  text.py
  main.py    demo.py      ingest.py    cli.py
  static/    index.html  style.css  app.js
deploy/huggingface/   Dockerfile + Space README for a Hugging Face Docker Space
data/docs/   sample documents (a fictional SaaS company, written for this demo)
tests/       pytest suite
docs/screenshots/
Dockerfile  docker-compose.yml  .env.example
```

## Possible next steps

- Hybrid search (BM25 + vectors) and a cross-encoder re-ranker
- Streaming answers over Server-Sent Events
- Conversation memory for follow-up questions
- An evaluation set (questions with expected sources) to measure retrieval quality
- Swap FAISS for Chroma, Qdrant or pgvector for multi-tenant deployments

## License

MIT
