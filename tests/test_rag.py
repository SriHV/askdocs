"""Tests for the RAG orchestration layer with stubbed embedder + LLM.

By injecting fakes for the OpenAI-backed components, we can exercise the full
ingest → search → cite pipeline without any network calls.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.rag import RAGService
from app.vectorstore import VectorStore


class FakeEmbedder:
    """Deterministic, content-aware embeddings for tests.

    Each text gets a vector with a small bump at the hash of each whitespace
    token, so semantically similar strings (sharing tokens) have higher cosine
    similarity than unrelated ones.
    """

    DIM = 32

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        for token in text.lower().split():
            vec[hash(token) % self.DIM] += 1.0
        return vec


class FakeLLM:
    def __init__(self) -> None:
        self.last_context: str | None = None

    def answer(self, question: str, context_block: str) -> str:
        self.last_context = context_block
        return f"Answer to {question!r} with {context_block.count('[')} passages."


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path, chunk_size=200, chunk_overlap=20, top_k=2)


@pytest.fixture
def service(settings, tmp_path) -> tuple[RAGService, VectorStore, FakeLLM]:
    store = VectorStore(tmp_path / "index.json")
    llm = FakeLLM()
    svc = RAGService(settings, store, embedder=FakeEmbedder(), llm=llm)
    return svc, store, llm


def test_ingest_indexes_chunks(service):
    svc, store, _ = service
    doc_id, n = svc.ingest("notes.md", b"Refunds within 30 days. Shipping is 3-5 days.")
    assert n >= 1
    assert store.chunk_count == n
    assert store.has_document(doc_id)


def test_ingest_rejects_empty_extraction(service):
    svc, _, _ = service
    with pytest.raises(ValueError, match="No extractable text"):
        svc.ingest("blank.txt", b"   \n\n   ")


def test_ask_with_empty_store_returns_placeholder(service):
    svc, _, llm = service
    resp = svc.ask("anything?")
    assert resp.citations == []
    assert "don't have any indexed documents" in resp.answer.lower()
    assert llm.last_context is None  # LLM was not called


def test_ask_returns_grounded_answer(service):
    svc, _, llm = service
    svc.ingest("policy.md", b"Refunds within 30 days of purchase.")
    resp = svc.ask("How long do I have for a refund?", top_k=1)
    assert resp.citations
    assert resp.citations[0].filename == "policy.md"
    assert llm.last_context is not None
    assert "[1]" in llm.last_context


def test_ask_respects_top_k(service):
    svc, _, _ = service
    svc.ingest(
        "multi.md",
        b"Refunds within 30 days. Shipping takes 3 days. Support is via email.",
    )
    resp = svc.ask("refund?", top_k=1)
    assert len(resp.citations) == 1
