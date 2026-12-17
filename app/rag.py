"""
The RAG pipeline, step by step.

RAG = Retrieval-Augmented Generation. The idea is simple:
  1. Split documents into small pieces ("chunks").
  2. Turn each chunk into numbers ("embeddings") so similar text
     ends up with similar numbers.
  3. When a question comes in, find the chunks whose numbers are
     closest to the question ("retrieval").
  4. Build the answer ONLY from those chunks, with citations,
     so the answer is grounded in the documents ("generation").

This file works with no API key at all:
  - Embeddings: a small TF-IDF vectorizer written in plain Python.
    TF-IDF gives rare, meaningful words more weight than common words.
  - Answers: an "extractive" answer that quotes the most relevant
    sentences from the retrieved chunks.

If OPENAI_API_KEY is set in the environment, the app can optionally
use OpenAI embeddings + a chat model instead (see OpenAIClient).
The key is read from the environment only — never hardcode a key.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field

# Words that carry almost no meaning for search. Removing them makes
# matching focus on the words that actually describe the content.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "what", "when", "where", "who", "whom", "which", "why", "how",
    "do", "does", "did", "can", "could", "should", "would", "will",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
    "us", "them", "my", "your", "his", "its", "our", "their",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "about",
    "and", "or", "but", "if", "then", "than", "so", "as", "into",
    "many", "much", "any", "all", "each", "per", "there", "this", "that",
}


def tokenize(text: str) -> list[str]:
    """Lowercase the text and keep only meaningful words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


# ---------------------------------------------------------------------------
# Step 1: chunking
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """One small piece of a document, plus where it came from."""

    chunk_id: str          # e.g. "handbook.txt#3"
    document: str          # original file name
    page: int | None       # PDF page number (1-based), None for txt/md
    text: str
    vector: dict[str, float] = field(default_factory=dict)  # TF-IDF vector
    embedding: list[float] | None = None                     # OpenAI vector


def chunk_text(
    text: str,
    document: str,
    page: int | None = None,
    chunk_size: int = 800,
    overlap: int = 150,
    start_index: int = 0,
) -> list[Chunk]:
    """
    Split text into chunks of about `chunk_size` characters.

    Why chunk at all? A whole document is too big to compare against a
    question, and too big to paste into an answer. Small chunks let us
    retrieve only the relevant part.

    Why overlap? If an important sentence sits exactly on a boundary,
    overlap means it appears whole in at least one chunk.
    """
    # Normalise whitespace so chunk sizes are predictable.
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []

    chunks: list[Chunk] = []
    step = max(1, chunk_size - overlap)
    index = start_index
    for start in range(0, len(clean), step):
        piece = clean[start : start + chunk_size].strip()
        if not piece:
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{document}#{index}",
                document=document,
                page=page,
                text=piece,
            )
        )
        index += 1
        if start + chunk_size >= len(clean):
            break
    return chunks


# ---------------------------------------------------------------------------
# Step 2: embeddings (TF-IDF fallback, no API key needed)
# ---------------------------------------------------------------------------

class TfidfIndex:
    """
    A tiny TF-IDF vector index in plain Python.

    Each chunk becomes a sparse vector {word: weight}. A word's weight
    is high when it appears often in this chunk (term frequency) but
    rarely across all chunks (inverse document frequency) — so words
    like "vacation" matter more than words like "company" if every
    chunk mentions the company.
    """

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.idf: dict[str, float] = {}

    def add(self, new_chunks: list[Chunk]) -> None:
        self.chunks.extend(new_chunks)
        self._rebuild()

    def clear(self) -> None:
        self.chunks = []
        self.idf = {}

    def _rebuild(self) -> None:
        # Document frequency: in how many chunks does each word appear?
        doc_freq: Counter[str] = Counter()
        tokenized: list[list[str]] = []
        for chunk in self.chunks:
            tokens = tokenize(chunk.text)
            tokenized.append(tokens)
            doc_freq.update(set(tokens))

        total = max(1, len(self.chunks))
        self.idf = {
            word: math.log((total + 1) / (count + 1)) + 1.0
            for word, count in doc_freq.items()
        }
        for chunk, tokens in zip(self.chunks, tokenized):
            chunk.vector = self._vectorize(tokens)

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vector = {
            word: (count / len(tokens)) * self.idf.get(word, 1.0)
            for word, count in counts.items()
        }
        # Normalise to unit length so cosine similarity is a simple
        # dot product and scores land between 0 and 1.
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {word: value / norm for word, value in vector.items()}

    def search(self, question: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        """Step 3: retrieval — return the top-k closest chunks."""
        query_vector = self._vectorize(tokenize(question))
        if not query_vector or not self.chunks:
            return []
        scored = []
        for chunk in self.chunks:
            # Cosine similarity = dot product of normalised vectors.
            score = sum(
                weight * chunk.vector.get(word, 0.0)
                for word, weight in query_vector.items()
            )
            scored.append((chunk, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


# ---------------------------------------------------------------------------
# Optional: OpenAI embeddings + chat (only if OPENAI_API_KEY is set)
# ---------------------------------------------------------------------------

class OpenAIClient:
    """
    Minimal OpenAI API client using only the standard library.

    Used only when OPENAI_API_KEY exists in the environment. Models can
    be overridden with OPENAI_EMBEDDING_MODEL / OPENAI_CHAT_MODEL.
    """

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.embedding_model = os.getenv(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        )
        self.chat_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

    def _post(self, path: str, payload: dict) -> dict:
        request = urllib.request.Request(
            f"https://api.openai.com/v1{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))

    def embed(self, texts: list[str]) -> list[list[float]]:
        result = self._post(
            "/embeddings", {"model": self.embedding_model, "input": texts}
        )
        return [item["embedding"] for item in result["data"]]

    def chat(self, system: str, user: str) -> str:
        result = self._post(
            "/chat/completions",
            {
                "model": self.chat_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0,
            },
        )
        return result["choices"][0]["message"]["content"].strip()


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Step 4: grounded answer generation
# ---------------------------------------------------------------------------

# If the best chunk scores below this, retrieval is too weak to trust,
# so the app says it doesn't know instead of guessing.
MIN_SCORE = 0.08

UNKNOWN_ANSWER = (
    "I don't know from these documents. "
    "Try asking about something the uploaded documents cover, "
    "or upload a document that contains the answer."
)


def extractive_answer(question: str, hits: list[tuple[Chunk, float]]) -> str:
    """
    Build an answer by quoting the most relevant sentences.

    This is the no-API-key path: every sentence in the answer comes
    directly from a retrieved chunk, with a citation like [1] that
    points to the source list shown under the answer.
    """
    question_words = set(tokenize(question))
    picked: list[tuple[float, int, str]] = []  # (score, citation no., sentence)

    for citation_no, (chunk, _score) in enumerate(hits, start=1):
        sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
        for sentence in sentences:
            sentence = sentence.strip()
            # Skip fragments cut off at a chunk boundary (no end mark)
            # and exact repeats caused by chunk overlap.
            if len(sentence) < 25 or sentence[-1] not in ".!?":
                continue
            if any(sentence == chosen for _s, _c, chosen in picked):
                continue
            overlap = len(question_words & set(tokenize(sentence)))
            if overlap:
                picked.append((overlap, citation_no, sentence))

    if not picked:
        return UNKNOWN_ANSWER

    picked.sort(key=lambda item: item[0], reverse=True)
    chosen = picked[:3]
    # Keep the answer readable: strongest sentence first.
    parts = [f"{sentence} [{citation}]" for _s, citation, sentence in chosen]
    return " ".join(parts)


def llm_answer(
    client: OpenAIClient, question: str, hits: list[tuple[Chunk, float]]
) -> str:
    """Ask the chat model to answer using ONLY the retrieved chunks."""
    context = "\n\n".join(
        f"[{i}] (source: {chunk.document}"
        + (f", page {chunk.page}" if chunk.page else "")
        + f")\n{chunk.text}"
        for i, (chunk, _score) in enumerate(hits, start=1)
    )
    system = (
        "You answer questions using only the numbered context passages. "
        "Cite every claim with its passage number like [1]. "
        "If the context does not contain the answer, reply exactly: "
        f'"{UNKNOWN_ANSWER}"'
    )
    user = f"Context:\n{context}\n\nQuestion: {question}"
    return client.chat(system, user)


class RagEngine:
    """
    Ties the pipeline together: index documents, answer questions.

    Mode is chosen automatically:
      - OPENAI_API_KEY set  -> OpenAI embeddings + chat answers
      - no key              -> local TF-IDF + extractive answers
    If an OpenAI call fails, it falls back to the local path so the
    demo never breaks.
    """

    def __init__(self) -> None:
        self.index = TfidfIndex()
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai = OpenAIClient(api_key) if api_key else None

    @property
    def mode(self) -> str:
        return "openai" if self.openai else "local-tfidf"

    @property
    def documents(self) -> list[str]:
        return sorted({chunk.document for chunk in self.index.chunks})

    def add_chunks(self, chunks: list[Chunk]) -> int:
        if self.openai and chunks:
            try:
                embeddings = self.openai.embed([c.text for c in chunks])
                for chunk, embedding in zip(chunks, embeddings):
                    chunk.embedding = embedding
            except Exception:
                # Fall back silently to TF-IDF; the app must keep working.
                for chunk in chunks:
                    chunk.embedding = None
        self.index.add(chunks)
        return len(chunks)

    def clear(self) -> None:
        self.index.clear()

    def _retrieve(
        self, question: str, top_k: int
    ) -> list[tuple[Chunk, float]]:
        # Prefer OpenAI embeddings when every chunk has one.
        if self.openai and self.index.chunks and all(
            c.embedding for c in self.index.chunks
        ):
            try:
                query_embedding = self.openai.embed([question])[0]
                scored = [
                    (chunk, cosine(query_embedding, chunk.embedding or []))
                    for chunk in self.index.chunks
                ]
                scored.sort(key=lambda pair: pair[1], reverse=True)
                return scored[:top_k]
            except Exception:
                pass  # fall through to TF-IDF
        return self.index.search(question, top_k=top_k)

    def ask(self, question: str, top_k: int = 4) -> dict:
        hits = self._retrieve(question, top_k=top_k)
        # Drop weak matches; what remains is the evidence for the answer.
        strong_hits = [(c, s) for c, s in hits if s >= MIN_SCORE]

        if not strong_hits:
            return {
                "answer": UNKNOWN_ANSWER,
                "grounded": False,
                "mode": self.mode,
                "sources": [],
            }

        if self.openai:
            try:
                answer = llm_answer(self.openai, question, strong_hits)
            except Exception:
                answer = extractive_answer(question, strong_hits)
        else:
            answer = extractive_answer(question, strong_hits)

        grounded = answer.strip() != UNKNOWN_ANSWER
        return {
            "answer": answer,
            "grounded": grounded,
            "mode": self.mode,
            "sources": [
                {
                    "citation": i,
                    "document": chunk.document,
                    "page": chunk.page,
                    "chunk_id": chunk.chunk_id,
                    "score": round(score, 4),
                    "text": chunk.text,
                }
                for i, (chunk, score) in enumerate(strong_hits, start=1)
            ]
            if grounded
            else [],
        }
