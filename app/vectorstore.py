"""A tiny, dependency-light persistent vector store.

Rather than pulling in a vector database, AskDocs stores embeddings in a single
JSON file and does brute-force cosine-similarity search with NumPy. For a
weekend project with up to a few thousand chunks this is plenty fast, and —
more importantly for learning — you can see exactly how retrieval works with no
magic. Swapping in FAISS / pgvector / Chroma later only touches this file.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class Chunk:
    id: str
    document_id: str
    filename: str
    chunk_index: int
    text: str
    embedding: list[float]


@dataclass
class SearchHit:
    chunk: Chunk
    score: float


class VectorStore:
    """In-memory store backed by a JSON file on disk.

    Thread-safe for the simple read/write patterns of a single-process server.
    """

    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None  # normalised embedding matrix
        self._load()

    # ---- persistence ----------------------------------------------------

    def _load(self) -> None:
        if not self._path.exists():
            return
        raw = json.loads(self._path.read_text())
        self._chunks = [Chunk(**c) for c in raw.get("chunks", [])]
        self._rebuild_matrix()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"chunks": [asdict(c) for c in self._chunks]}
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(self._path)  # atomic on POSIX

    def _rebuild_matrix(self) -> None:
        if not self._chunks:
            self._matrix = None
            return
        mat = np.array([c.embedding for c in self._chunks], dtype=np.float32)
        # Pre-normalise so similarity is a single dot product at query time.
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._matrix = mat / norms

    # ---- mutations ------------------------------------------------------

    def add_document(
        self,
        filename: str,
        texts: list[str],
        embeddings: list[list[float]],
    ) -> tuple[str, int]:
        """Add all chunks of one document. Returns (document_id, chunks_added)."""
        if len(texts) != len(embeddings):
            raise ValueError("texts and embeddings length mismatch")

        document_id = uuid.uuid4().hex[:12]
        with self._lock:
            for i, (text, emb) in enumerate(zip(texts, embeddings, strict=True)):
                self._chunks.append(
                    Chunk(
                        id=uuid.uuid4().hex,
                        document_id=document_id,
                        filename=filename,
                        chunk_index=i,
                        text=text,
                        embedding=emb,
                    )
                )
            self._rebuild_matrix()
            self._save()
        return document_id, len(texts)

    def delete_document(self, document_id: str) -> int:
        with self._lock:
            before = len(self._chunks)
            self._chunks = [c for c in self._chunks if c.document_id != document_id]
            removed = before - len(self._chunks)
            if removed:
                self._rebuild_matrix()
                self._save()
        return removed

    # ---- queries --------------------------------------------------------

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        """Return the ``top_k`` most similar chunks by cosine similarity."""
        if self._matrix is None or not self._chunks:
            return []

        q = np.array(query_embedding, dtype=np.float32)
        qn = np.linalg.norm(q)
        if qn == 0:
            return []
        q = q / qn

        scores = self._matrix @ q  # cosine similarity, since both are normalised
        k = min(top_k, len(self._chunks))
        # argpartition for the top-k, then sort just those.
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [SearchHit(chunk=self._chunks[i], score=float(scores[i])) for i in top_idx]

    # ---- introspection --------------------------------------------------

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def documents(self) -> list[dict]:
        """Summarise indexed documents — one entry per document_id."""
        counts: dict[str, dict] = {}
        for c in self._chunks:
            entry = counts.setdefault(
                c.document_id,
                {"document_id": c.document_id, "filename": c.filename, "chunks": 0},
            )
            entry["chunks"] += 1
        return list(counts.values())

    def has_document(self, document_id: str) -> bool:
        return any(c.document_id == document_id for c in self._chunks)
