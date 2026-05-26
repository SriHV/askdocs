"""The RAG orchestration layer: ingest documents and answer questions.

Flow for a question:
    embed(question) -> vector search -> build numbered context -> LLM -> answer

The context-building helpers are pure functions so they can be unit tested
without any API calls. The Embedder and ChatLLM are injected so tests can swap
in fakes — see ``tests/test_rag.py`` for an example.
"""

from __future__ import annotations

from typing import Protocol

from .config import Settings
from .embeddings import Embedder
from .ingestion import chunk_text, extract_text
from .llm import ChatLLM
from .schemas import AskResponse, Citation
from .vectorstore import SearchHit, VectorStore


class _EmbedderLike(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class _LLMLike(Protocol):
    def answer(self, question: str, context_block: str) -> str: ...


def build_context_block(hits: list[SearchHit]) -> str:
    """Render retrieved chunks as a numbered context block for the prompt."""
    return "\n\n".join(f"[{i}] {hit.chunk.text}" for i, hit in enumerate(hits, start=1))


def build_citations(hits: list[SearchHit], snippet_len: int = 240) -> list[Citation]:
    citations = []
    for hit in hits:
        text = hit.chunk.text
        snippet = text if len(text) <= snippet_len else text[:snippet_len].rstrip() + "…"
        citations.append(
            Citation(
                document_id=hit.chunk.document_id,
                filename=hit.chunk.filename,
                chunk_index=hit.chunk.chunk_index,
                score=round(hit.score, 4),
                snippet=snippet,
            )
        )
    return citations


class RAGService:
    """Bundles the store + embedder + LLM into the two operations the API needs."""

    def __init__(
        self,
        settings: Settings,
        store: VectorStore,
        embedder: _EmbedderLike | None = None,
        llm: _LLMLike | None = None,
    ):
        self._settings = settings
        self._store = store
        self._embedder = embedder if embedder is not None else Embedder(settings)
        self._llm = llm if llm is not None else ChatLLM(settings)

    def ingest(self, filename: str, data: bytes) -> tuple[str, int]:
        text = extract_text(filename, data)
        chunks = chunk_text(
            text,
            chunk_size=self._settings.chunk_size,
            overlap=self._settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError("No extractable text found in the document.")
        embeddings = self._embedder.embed_texts(chunks)
        return self._store.add_document(filename, chunks, embeddings)

    def ask(self, question: str, top_k: int | None = None) -> AskResponse:
        k = top_k or self._settings.top_k
        query_vec = self._embedder.embed_query(question)
        hits = self._store.search(query_vec, top_k=k)

        if not hits:
            return AskResponse(
                answer="I don't have any indexed documents to answer from yet. "
                "Upload a document first.",
                citations=[],
            )

        context_block = build_context_block(hits)
        answer = self._llm.answer(question, context_block)
        return AskResponse(answer=answer, citations=build_citations(hits))
