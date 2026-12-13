"""Core RAG pipeline: PDF extraction, sentence-aware chunking, FAISS persistence, and Claude QA."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, Iterable

import faiss
import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

EMBED_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_OVERLAP = 150
DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.25
DEFAULT_STORAGE_DIR = Path("storage")
DEFAULT_CLAUDE_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")

SYSTEM_PROMPT = """You are a helpful document question-answering assistant.
Answer the user's question ONLY using the provided numbered context passages ([1], [2], ...).
Rules:
1. Rely strictly on the provided context. Do not use outside knowledge or make assumptions beyond what is stated.
2. Cite your sources inline using bracketed numbers like [1] or [1][2] right after the claim they support.
3. If the provided context does not contain enough information to answer the question, explicitly say that the answer is not found in the provided documents.
4. Keep your answer clear, accurate, and concise."""


@dataclass
class Chunk:
    """A text chunk extracted from a PDF page with provenance metadata."""

    text: str
    source: str
    page: int
    chunk_index: int = 0


@dataclass
class RetrievedChunk:
    """A retrieved chunk paired with its cosine similarity score."""

    chunk: Chunk
    score: float
    rank: int


def extract_pdf_pages(
    file_obj: str | Path | BinaryIO,
    source_name: str | None = None,
) -> list[tuple[str, int, str]]:
    """Extract text page by page from a PDF.

    Returns a list of (source_name, page_number_1_based, page_text) tuples.
    """
    if isinstance(file_obj, (str, Path)):
        path = Path(file_obj)
        resolved_name = source_name or path.name
        reader = PdfReader(str(path))
    else:
        resolved_name = source_name or getattr(file_obj, "name", "uploaded.pdf")
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        reader = PdfReader(file_obj)

    pages: list[tuple[str, int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _normalize_whitespace(raw_text)
        if cleaned:
            pages.append((resolved_name, page_num, cleaned))
    return pages


def _normalize_whitespace(text: str) -> str:
    """Collapse erratic PDF line breaks and repeated whitespace while keeping paragraphs readable."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences, preserving punctuation."""
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip())
    sentences: list[str] = []
    for part in parts:
        cleaned = re.sub(r"\s+", " ", part).strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences


def _split_long_unit(unit: str, chunk_size: int, overlap: int) -> list[str]:
    """Fallback word-boundary splitter for a single sentence longer than chunk_size."""
    words = unit.split(" ")
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        addition = len(word) if not current else len(word) + 1
        if current and current_len + addition > chunk_size:
            pieces.append(" ".join(current))
            # Build overlap from trailing words
            overlap_words: list[str] = []
            overlap_len = 0
            for prev_word in reversed(current):
                w_add = len(prev_word) if not overlap_words else len(prev_word) + 1
                if overlap_len + w_add > overlap:
                    break
                overlap_words.insert(0, prev_word)
                overlap_len += w_add
            current = overlap_words
            current_len = overlap_len

        if len(word) > chunk_size and not current:
            # Extremely long unbroken token: hard-slice with overlap
            step = max(1, chunk_size - overlap)
            for start in range(0, len(word), step):
                pieces.append(word[start : start + chunk_size])
            continue

        current.append(word)
        current_len = len(" ".join(current))

    if current:
        pieces.append(" ".join(current))
    return pieces


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """Split text into ~chunk_size character chunks with overlap, preferring sentence boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [re.sub(r"\s+", " ", cleaned).strip()]

    sentences = _split_into_sentences(cleaned)
    units: list[str] = []
    for sent in sentences:
        if len(sent) <= chunk_size:
            units.append(sent)
        else:
            units.extend(_split_long_unit(sent, chunk_size, overlap))

    chunks: list[str] = []
    current_units: list[str] = []
    current_len = 0

    for unit in units:
        addition = len(unit) if not current_units else len(unit) + 1
        if current_units and current_len + addition > chunk_size:
            chunks.append(" ".join(current_units))
            # Retain trailing sentences up to overlap characters
            overlap_units: list[str] = []
            overlap_len = 0
            for prev in reversed(current_units):
                p_add = len(prev) if not overlap_units else len(prev) + 1
                if overlap_len + p_add > overlap:
                    break
                overlap_units.insert(0, prev)
                overlap_len += p_add
            current_units = overlap_units
            current_len = overlap_len

        current_units.append(unit)
        current_len = len(" ".join(current_units))

    if current_units:
        last_chunk = " ".join(current_units)
        if not chunks or last_chunk != chunks[-1]:
            chunks.append(last_chunk)

    return chunks


def chunk_pdf_pages(
    pages: Iterable[tuple[str, int, str]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Chunk extracted PDF pages while preserving source file name and page number."""
    chunks: list[Chunk] = []
    for source, page_num, text in pages:
        for idx, piece in enumerate(split_text(text, chunk_size=chunk_size, overlap=overlap)):
            chunks.append(
                Chunk(
                    text=piece,
                    source=source,
                    page=page_num,
                    chunk_index=idx,
                )
            )
    return chunks


def compute_bytes_hash(data: bytes) -> str:
    """Return a SHA-256 hex digest for deduplicating indexed PDFs."""
    return hashlib.sha256(data).hexdigest()


class PDFVectorStore:
    """FAISS IndexFlatIP vector store with disk persistence for chunk embeddings and metadata."""

    def __init__(
        self,
        storage_dir: str | Path = DEFAULT_STORAGE_DIR,
        embed_model_name: str = EMBED_MODEL,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_OVERLAP,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.index_path = self.storage_dir / "index.faiss"
        self.metadata_path = self.storage_dir / "metadata.json"
        self.embed_model_name = embed_model_name
        self.chunk_size = chunk_size
        self.overlap = overlap

        self._embedder: SentenceTransformer | None = None
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[Chunk] = []
        self.indexed_files: dict[str, dict[str, str | int]] = {}

        self.load()

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embed_model_name)
        return self._embedder

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings."""
        vectors = self.embedder.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        faiss.normalize_L2(vectors)
        return vectors

    def load(self) -> None:
        """Load persisted FAISS index and chunk metadata from disk if present."""
        if self.index_path.exists() and self.metadata_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            payload = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.chunks = [Chunk(**item) for item in payload.get("chunks", [])]
            self.indexed_files = payload.get("indexed_files", {})
            saved_model = payload.get("embed_model")
            if saved_model and saved_model != self.embed_model_name:
                raise ValueError(
                    f"Persisted index uses '{saved_model}', expected '{self.embed_model_name}'."
                )
        else:
            self.index = None
            self.chunks = []
            self.indexed_files = {}

    def save(self) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))
        payload = {
            "embed_model": self.embed_model_name,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "indexed_files": self.indexed_files,
            "chunks": [asdict(chunk) for chunk in self.chunks],
        }
        self.metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def clear(self) -> None:
        """Remove all indexed chunks and delete persisted index files."""
        self.index = None
        self.chunks = []
        self.indexed_files = {}
        if self.index_path.exists():
            self.index_path.unlink()
        if self.metadata_path.exists():
            self.metadata_path.unlink()

    def add_pdf(
        self,
        file_obj: str | Path | BinaryIO,
        source_name: str | None = None,
    ) -> dict[str, str | int | bool]:
        """Extract, chunk, embed, and persist a single PDF if not already indexed."""
        if isinstance(file_obj, (str, Path)):
            path = Path(file_obj)
            resolved_name = source_name or path.name
            raw_bytes = path.read_bytes()
            pages = extract_pdf_pages(path, source_name=resolved_name)
        else:
            resolved_name = source_name or getattr(file_obj, "name", "uploaded.pdf")
            if hasattr(file_obj, "seek"):
                file_obj.seek(0)
            raw_bytes = file_obj.read()
            if hasattr(file_obj, "seek"):
                file_obj.seek(0)
            pages = extract_pdf_pages(file_obj, source_name=resolved_name)

        file_hash = compute_bytes_hash(raw_bytes)
        if file_hash in self.indexed_files:
            existing = self.indexed_files[file_hash]
            return {
                "source": resolved_name,
                "pages": existing.get("pages", 0),
                "chunks": 0,
                "skipped": True,
            }

        new_chunks = chunk_pdf_pages(
            pages,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )
        if not new_chunks:
            return {
                "source": resolved_name,
                "pages": len(pages),
                "chunks": 0,
                "skipped": False,
            }

        embeddings = self._encode([chunk.text for chunk in new_chunks])
        if self.index is None:
            self.index = faiss.IndexFlatIP(embeddings.shape[1])

        self.index.add(embeddings)
        self.chunks.extend(new_chunks)
        self.indexed_files[file_hash] = {
            "source": resolved_name,
            "pages": len(pages),
            "chunks": len(new_chunks),
        }
        self.save()

        return {
            "source": resolved_name,
            "pages": len(pages),
            "chunks": len(new_chunks),
            "skipped": False,
        }

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> list[RetrievedChunk]:
        """Search the FAISS index for the top-k passages meeting min_score."""
        if not query.strip() or self.index is None or self.index.ntotal == 0:
            return []

        k = max(1, min(top_k, self.index.ntotal))
        query_vec = self._encode([query])
        scores, indices = self.index.search(query_vec, k)

        results: list[RetrievedChunk] = []
        rank = 1
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            score_val = float(score)
            if score_val < min_score:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=score_val,
                    rank=rank,
                )
            )
            rank += 1
        return results


def format_context(results: list[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered passages [1], [2], ... for the LLM prompt."""
    blocks = []
    for item in results:
        c = item.chunk
        blocks.append(f"[{item.rank}] (Source: {c.source}, Page {c.page})\n{c.text}")
    return "\n\n".join(blocks)


def generate_answer(
    question: str,
    results: list[RetrievedChunk],
    api_key: str | None = None,
    model: str = DEFAULT_CLAUDE_MODEL,
) -> str:
    """Call Anthropic Claude with numbered passages and strict grounding instructions."""
    if not results:
        return (
            "I couldn't find any sufficiently relevant passages in the uploaded documents "
            "to answer that question."
        )

    resolved_key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to your environment or .env file."
        )

    from anthropic import Anthropic

    context_text = format_context(results)
    user_message = (
        f"Context passages:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above and cite passages inline like [1]."
    )

    client = Anthropic(api_key=resolved_key)
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        temperature=0.0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    text_parts = [
        block.text for block in response.content if getattr(block, "type", None) == "text"
    ]
    return "\n".join(text_parts).strip()


def answer_question(
    store: PDFVectorStore,
    question: str,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    api_key: str | None = None,
    model: str = DEFAULT_CLAUDE_MODEL,
) -> tuple[str, list[RetrievedChunk]]:
    """Retrieve relevant passages from the store and generate a grounded answer."""
    results = store.retrieve(question, top_k=top_k, min_score=min_score)
    answer = generate_answer(question, results, api_key=api_key, model=model)
    return answer, results
