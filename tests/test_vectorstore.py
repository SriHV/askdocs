"""Tests for the vector store retrieval math and persistence — no API key."""

from app.rag import build_citations, build_context_block
from app.vectorstore import VectorStore


def _emb(vec):
    return list(map(float, vec))


def test_search_ranks_by_cosine_similarity(tmp_path):
    store = VectorStore(tmp_path / "index.json")
    # Three orthogonal-ish vectors; query should match the first best.
    store.add_document(
        "doc.txt",
        ["alpha", "beta", "gamma"],
        [_emb([1, 0, 0]), _emb([0, 1, 0]), _emb([0, 0, 1])],
    )
    hits = store.search(_emb([0.9, 0.1, 0]), top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk.text == "alpha"
    assert hits[0].score > hits[1].score
    assert 0.0 <= hits[0].score <= 1.0


def test_persistence_round_trip(tmp_path):
    path = tmp_path / "index.json"
    store = VectorStore(path)
    doc_id, n = store.add_document("d.txt", ["hello"], [_emb([1, 2, 3])])
    assert n == 1

    # Re-open from disk — data should survive.
    reopened = VectorStore(path)
    assert reopened.chunk_count == 1
    assert reopened.documents()[0]["document_id"] == doc_id


def test_delete_document(tmp_path):
    store = VectorStore(tmp_path / "index.json")
    doc_id, _ = store.add_document("d.txt", ["a", "b"], [_emb([1, 0]), _emb([0, 1])])
    assert store.chunk_count == 2
    removed = store.delete_document(doc_id)
    assert removed == 2
    assert store.chunk_count == 0


def test_search_on_empty_store_returns_empty(tmp_path):
    store = VectorStore(tmp_path / "index.json")
    assert store.search(_emb([1, 0]), top_k=3) == []


def test_context_block_is_numbered(tmp_path):
    store = VectorStore(tmp_path / "index.json")
    store.add_document("d.txt", ["first", "second"], [_emb([1, 0]), _emb([0, 1])])
    hits = store.search(_emb([1, 0]), top_k=2)
    block = build_context_block(hits)
    assert "[1]" in block and "[2]" in block


def test_citations_truncate_long_snippets(tmp_path):
    store = VectorStore(tmp_path / "index.json")
    long_text = "word " * 200
    store.add_document("d.txt", [long_text], [_emb([1, 0])])
    hits = store.search(_emb([1, 0]), top_k=1)
    cites = build_citations(hits, snippet_len=50)
    assert cites[0].snippet.endswith("…")
    assert len(cites[0].snippet) <= 51
