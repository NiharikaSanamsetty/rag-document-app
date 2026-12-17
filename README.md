# RAG Document Q&A

A small, working **Retrieval-Augmented Generation (RAG)** app: upload a document
(PDF, TXT, or Markdown), ask questions in plain English, and get answers that are
**grounded in your documents** — with citations showing exactly which part of which
document each answer came from.

It runs **with no API key at all**. Out of the box it uses a local TF-IDF vector
index and extractive answers (quoting the most relevant sentences). If you set an
`OPENAI_API_KEY`, it optionally upgrades to OpenAI embeddings + chat-model answers.

> Demo instantly: start the app, click **Load sample handbook**, then ask
> *"How many vacation days do employees get?"*

## Screenshots

![RAG Document Q&A home screen with the sample handbook indexed](screenshots/01-home.png)

![Grounded answer with cited sources](screenshots/02-cited-answer.png)

---

## What it does

- Upload PDF / TXT / MD documents and index them in seconds
- Ask natural-language questions about the uploaded documents
- Answers cite their sources like `[1]`, with document name, PDF page number,
  chunk id, and a similarity score for every source chunk
- If the documents don't contain the answer, the app says
  *"I don't know from these documents"* instead of guessing
- Clean single-page web UI served by the FastAPI backend
- Optional OpenAI mode (embeddings + chat) when `OPENAI_API_KEY` is set,
  with automatic fallback to local mode if a call fails

## Stack (what the code actually uses)

| Piece | Technology |
|---|---|
| Backend API | Python 3.10+ with **FastAPI** + Uvicorn |
| PDF reading | **pypdf** (page-by-page, so citations keep page numbers) |
| Embeddings (default) | **TF-IDF** vectorizer written in plain Python (`app/rag.py`) |
| Vector search | Cosine similarity over TF-IDF vectors, in memory |
| Answers (default) | Extractive: most relevant sentences, with citations |
| Embeddings + answers (optional) | OpenAI API (`text-embedding-3-small`, `gpt-4o-mini` by default) via the standard library — no extra SDK needed |
| Frontend | Plain HTML/CSS/JavaScript, no build step |
| Tests | Plain-Python test script, also pytest-compatible |

**Not used yet (planned integrations):** LangChain, a persistent vector database
such as Chroma or pgvector, user accounts/auth, and cloud deployment. See
[Future improvements](#future-improvements).

## How RAG works, step by step (simple version)

Think of it like an open-book exam. Instead of memorising everything, the app
looks up the right pages first, then answers from those pages.

```mermaid
flowchart LR
    A[Upload document<br/>PDF / TXT / MD] --> B[Split into chunks<br/>~800 chars, with overlap]
    B --> C[Embeddings<br/>each chunk becomes numbers]
    C --> D[(Vector index<br/>in memory)]
    E[Your question] --> F[Embed the question]
    F --> G[Retrieval<br/>top-k closest chunks<br/>by cosine similarity]
    D --> G
    G --> H{Score strong<br/>enough?}
    H -- No --> I["I don't know<br/>from these documents"]
    H -- Yes --> J[Grounded answer<br/>with citations]
```

1. **Document loading** (`app/documents.py`) — the file is read as text.
   PDFs are read page by page so every piece remembers its page number.
2. **Chunking** (`chunk_text` in `app/rag.py`) — the text is split into
   ~800-character chunks with 150 characters of overlap. Chunks are small
   enough to search precisely; overlap means a sentence on a boundary still
   appears whole in at least one chunk.
3. **Embeddings** — each chunk becomes a list of numbers (a vector) that
   captures what it is about. By default this is TF-IDF: rare, meaningful
   words get high weights, common words get low weights. With an OpenAI key,
   chunks are embedded with `text-embedding-3-small` instead.
4. **Retrieval** — your question is embedded the same way, and the app finds
   the top-k chunks with the highest **cosine similarity** to the question.
   Those chunks, with their scores, are shown as sources.
5. **Grounded generation** — the answer is built only from the retrieved
   chunks. In local mode it quotes the most relevant sentences with `[1]`,
   `[2]` citations. In OpenAI mode the chat model is instructed to answer
   only from the numbered context and cite every claim.
6. **Refusal path** — if the best chunk's similarity score is below a
   threshold (0.08), retrieval is too weak to trust, so the app answers
   *"I don't know from these documents"* rather than hallucinating.

## Setup and run

You need Python 3.10 or newer. No API key is required.

### macOS / Linux

```bash
cd rag-document-app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Windows (PowerShell)

```powershell
cd rag-document-app
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open **http://127.0.0.1:8000** in your browser, click
**Load sample handbook**, and ask a question.

### Optional: OpenAI mode

Copy `.env.example` to `.env` (or export the variables in your terminal) and
set your own key. Never commit a real key to git.

```bash
export OPENAI_API_KEY="your-key-here"   # macOS/Linux
uvicorn app.main:app --reload
```

The UI status line shows which mode is active (`local-tfidf` or `openai`).

## Sample questions (for the sample handbook)

The sample document is a fictional company handbook (`sample/sample_handbook.txt`),
included only so you can demo the app instantly.

1. How many vacation days do employees get? → *20 days*
2. What is the remote work policy? → *office Tuesdays and Thursdays, remote other days*
3. How much is the annual learning budget? → *2000 dollars*

Try an out-of-scope question too — *"What is the capital city of France?"* —
and watch the app refuse instead of guessing.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Web UI |
| `GET` | `/api/health` | Status, mode, indexed documents/chunk count |
| `POST` | `/api/documents` | Upload + index a PDF/TXT/MD file (multipart form) |
| `POST` | `/api/sample` | Index the built-in sample handbook |
| `GET` | `/api/documents` | List indexed documents |
| `DELETE` | `/api/documents` | Clear the index |
| `POST` | `/api/ask` | `{"question": "...", "top_k": 4}` → answer + cited sources |

## Project structure

```
rag-document-app/
├── app/
│   ├── main.py        # FastAPI endpoints + serving the UI
│   ├── rag.py         # chunking, TF-IDF index, retrieval, grounded answers,
│   │                  # optional OpenAI client
│   └── documents.py   # PDF/TXT/MD loading (keeps PDF page numbers)
├── static/
│   └── index.html     # single-page UI (plain HTML/CSS/JS)
├── sample/
│   └── sample_handbook.txt   # fictional sample document for instant demo
├── tests/
│   └── test_rag.py    # chunking, retrieval, grounding, refusal tests
├── requirements.txt
├── .env.example       # optional OpenAI settings (no real key)
└── LINKEDIN.md        # LinkedIn project entry, post draft, interview Q&A
```

## Run the tests

```bash
python -m tests.test_rag
# or, if pytest is installed:
pytest
```

Tests cover chunking with overlap, retrieval relevance, grounded answers with
citations, and the out-of-scope refusal path. They always use local mode, so
they need no API key and no network.

## What I learned / interview talking points

- **Chunking matters.** Chunk size and overlap directly change retrieval
  quality: too large and answers get diluted, too small and context is lost.
  I used ~800 characters with 150 overlap as a starting point and would tune
  it with real questions.
- **Embeddings turn meaning into geometry.** TF-IDF is a simple, explainable
  baseline; neural embeddings (like OpenAI's) capture synonyms and semantics
  that keyword overlap misses. The code supports both behind one interface.
- **Cosine similarity** compares vector direction, not length, so a short
  chunk and a long chunk about the same topic still match.
- **Grounding prevents hallucination.** The answer is built only from
  retrieved chunks, every claim carries a citation, and weak retrieval
  triggers an explicit "I don't know" instead of a confident guess.
- **Citations build trust.** Showing document, page, chunk id, and score lets
  a user verify any answer in seconds.
- **Evaluation ideas:** build a small set of question/expected-answer pairs,
  measure how often the right chunk is in the top-k (recall@k), check that
  out-of-scope questions are refused, and compare TF-IDF vs neural embeddings
  on the same questions.

## Future improvements

- **LangChain integration** for document loaders, text splitters, and chains
  (planned — not used in the current code)
- **Persistent vector database** (Chroma or pgvector) so the index survives
  restarts and scales beyond memory
- **Better chunking**: split on headings/sentences instead of fixed sizes
- **Hybrid search**: combine keyword (BM25) and vector retrieval, plus a
  re-ranker for the top results
- **Auth + multi-user document collections**
- **Deployment**: containerise with Docker and deploy the FastAPI app
- **Evaluation dashboard**: track recall@k and refusal accuracy over time

## Notes and limits

- The index lives in memory; restarting the app clears it. Re-upload or reload
  the sample to demo again.
- TF-IDF matches shared words, so questions using very different wording from
  the document may retrieve poorly — that is exactly what neural embeddings
  (OpenAI mode) improve.
- The sample handbook is fictional and included for demonstration only.
