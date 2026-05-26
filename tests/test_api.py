"""API-level tests using FastAPI's TestClient.

The RAG and store dependencies are overridden with in-memory fakes (see
``conftest.py``) so the HTTP layer is tested without any OpenAI calls. This
demonstrates FastAPI's dependency-override pattern, which is one of the
cleanest things about testing FastAPI apps.
"""

from __future__ import annotations


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_upload_document(client):
    r = client.post(
        "/documents",
        files={"file": ("f.txt", b"hello world", "text/plain")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["document_id"] == "doc123"
    assert body["chunks_added"] == 3
    assert body["filename"] == "f.txt"


def test_empty_upload_rejected(client):
    r = client.post("/documents", files={"file": ("f.txt", b"", "text/plain")})
    assert r.status_code == 400


def test_oversized_upload_rejected(client):
    big = b"x" * (10 * 1024 * 1024 + 1)
    r = client.post("/documents", files={"file": ("big.txt", big, "text/plain")})
    assert r.status_code == 413


def test_ask(client, fake_rag):
    r = client.post("/ask", json={"question": "What is the policy?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "A grounded answer [1]."
    assert body["citations"][0]["score"] == 0.91
    assert fake_rag.last_question == "What is the policy?"


def test_ask_passes_top_k_override(client, fake_rag):
    r = client.post("/ask", json={"question": "hi", "top_k": 7})
    assert r.status_code == 200
    assert fake_rag.last_top_k == 7


def test_ask_validation_error_on_empty_question(client):
    r = client.post("/ask", json={"question": ""})
    assert r.status_code == 422


def test_ask_validation_error_on_top_k_out_of_range(client):
    r = client.post("/ask", json={"question": "hi", "top_k": 0})
    assert r.status_code == 422
    r = client.post("/ask", json={"question": "hi", "top_k": 999})
    assert r.status_code == 422


def test_list_documents_empty(client):
    r = client.get("/documents")
    assert r.status_code == 200
    body = r.json()
    assert body == {"documents": 0, "chunks": 0, "docs": []}


def test_list_and_delete_document(client, store):
    doc_id, _ = store.add_document("d.txt", ["a", "b"], [[1.0, 0.0], [0.0, 1.0]])

    r = client.get("/documents")
    body = r.json()
    assert body["documents"] == 1
    assert body["chunks"] == 2
    assert body["docs"][0]["document_id"] == doc_id

    r = client.delete(f"/documents/{doc_id}")
    assert r.status_code == 200
    assert r.json()["chunks_removed"] == 2
    assert store.chunk_count == 0


def test_delete_unknown_document_404(client):
    r = client.delete("/documents/does-not-exist")
    assert r.status_code == 404
