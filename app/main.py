"""
FastAPI backend for the RAG Document Q&A app.

Endpoints:
  GET    /                the web UI (static/index.html)
  GET    /api/health      status, mode (local-tfidf or openai), counts
  POST   /api/documents   upload a PDF/TXT/MD file and index it
  POST   /api/sample      index the built-in sample handbook
  GET    /api/documents   list indexed documents
  DELETE /api/documents   clear the index
  POST   /api/ask         {"question": "...", "top_k": 4} -> answer + sources

Run it with:  uvicorn app.main:app --reload
Then open:    http://127.0.0.1:8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .documents import SUPPORTED_EXTENSIONS, load_document
from .rag import RagEngine

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_HTML = BASE_DIR / "static" / "index.html"
SAMPLE_FILE = BASE_DIR / "sample" / "sample_handbook.txt"

app = FastAPI(title="RAG Document Q&A", version="1.0.0")
engine = RagEngine()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/")
def home() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "mode": engine.mode,  # "local-tfidf" (no key) or "openai"
        "documents": engine.documents,
        "chunks": len(engine.index.chunks),
    }


@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...)) -> dict:
    filename = file.filename or "document"
    if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type. Please upload one of: "
                f"{', '.join(SUPPORTED_EXTENSIONS)}"
            ),
        )
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    try:
        chunks = load_document(filename, data)
    except Exception as error:  # unreadable/corrupt file
        raise HTTPException(
            status_code=400, detail=f"Could not read '{filename}': {error}"
        ) from error
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail=f"No readable text found in '{filename}'.",
        )
    added = engine.add_chunks(chunks)
    return {
        "document": filename,
        "chunks_added": added,
        "total_chunks": len(engine.index.chunks),
        "documents": engine.documents,
    }


@app.post("/api/sample")
def load_sample() -> dict:
    """Index the sample handbook so the app can be demoed instantly."""
    data = SAMPLE_FILE.read_bytes()
    chunks = load_document(SAMPLE_FILE.name, data)
    added = engine.add_chunks(chunks)
    return {
        "document": SAMPLE_FILE.name,
        "chunks_added": added,
        "total_chunks": len(engine.index.chunks),
        "documents": engine.documents,
    }


@app.get("/api/documents")
def list_documents() -> dict:
    return {
        "documents": engine.documents,
        "chunks": len(engine.index.chunks),
    }


@app.delete("/api/documents")
def clear_documents() -> dict:
    engine.clear()
    return {"documents": [], "chunks": 0}


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    if not engine.index.chunks:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Upload a document or load the sample first.",
        )
    return engine.ask(request.question, top_k=request.top_k)
