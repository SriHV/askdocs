"""Shared pytest fixtures.

The FastAPI ``app`` is a module-level singleton, so dependency overrides leak
between tests if you set them at import time. These fixtures attach overrides
for the duration of a test and reset them on teardown, which keeps each test
independent.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app, get_rag, get_store
from app.schemas import AskResponse, Citation
from app.vectorstore import VectorStore


class FakeRAG:
    """RAG stand-in for HTTP-layer tests — no OpenAI calls."""

    def __init__(self) -> None:
        self.last_question: str | None = None
        self.last_top_k: int | None = None

    def ingest(self, filename: str, data: bytes) -> tuple[str, int]:
        return "doc123", 3

    def ask(self, question: str, top_k: int | None = None) -> AskResponse:
        self.last_question = question
        self.last_top_k = top_k
        return AskResponse(
            answer="A grounded answer [1].",
            citations=[
                Citation(
                    document_id="doc123",
                    filename="f.txt",
                    chunk_index=0,
                    score=0.91,
                    snippet="context snippet",
                )
            ],
        )


@pytest.fixture
def fake_rag() -> FakeRAG:
    return FakeRAG()


@pytest.fixture
def store(tmp_path) -> VectorStore:
    return VectorStore(tmp_path / "index.json")


@pytest.fixture
def client(fake_rag: FakeRAG, store: VectorStore):
    app.dependency_overrides[get_rag] = lambda: fake_rag
    app.dependency_overrides[get_store] = lambda: store
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()
