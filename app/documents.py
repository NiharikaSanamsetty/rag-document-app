"""
Document loading: turn an uploaded file into text chunks.

Supported types: PDF (.pdf), plain text (.txt), Markdown (.md).
PDFs are read page by page so each chunk remembers its page number —
that is what lets citations say "handbook.pdf, page 3".
"""

from __future__ import annotations

import io

from .rag import Chunk, chunk_text

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")


def load_document(filename: str, data: bytes) -> list[Chunk]:
    """Parse one uploaded file and return its chunks."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return _load_pdf(filename, data)
    if lower.endswith((".txt", ".md")):
        text = data.decode("utf-8", errors="replace")
        return chunk_text(text, document=filename)
    raise ValueError(
        f"Unsupported file type for '{filename}'. "
        f"Please upload one of: {', '.join(SUPPORTED_EXTENSIONS)}"
    )


def _load_pdf(filename: str, data: bytes) -> list[Chunk]:
    # Imported here so the app still starts if pypdf is missing and
    # the user only uploads .txt/.md files.
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    chunks: list[Chunk] = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        chunks.extend(
            chunk_text(
                page_text,
                document=filename,
                page=page_number,
                start_index=len(chunks),
            )
        )
    return chunks
