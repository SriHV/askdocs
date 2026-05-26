"""Tests for the pure ingestion/chunking logic — no API key required."""

import pytest

from app.ingestion import (
    UnsupportedFileType,
    chunk_text,
    extract_text,
    normalize,
)


def test_normalize_collapses_whitespace():
    raw = "Hello   world\r\n\r\n\r\n\r\nFoo\tbar"
    assert normalize(raw) == "Hello world\n\nFoo bar"


def test_extract_text_txt():
    assert extract_text("notes.txt", b"plain text") == "plain text"


def test_extract_text_md_treated_as_text():
    assert extract_text("readme.md", b"# Heading\nbody") == "# Heading\nbody"


def test_extract_text_extension_is_case_insensitive():
    assert extract_text("NOTES.TXT", b"hi") == "hi"


def test_extract_text_handles_no_extension():
    with pytest.raises(UnsupportedFileType):
        extract_text("README", b"data")


def test_extract_text_rejects_unknown_extension():
    with pytest.raises(UnsupportedFileType):
        extract_text("archive.zip", b"data")


def test_extract_text_invalid_utf8_does_not_crash():
    # `errors="replace"` should turn bad bytes into U+FFFD instead of raising.
    out = extract_text("garbled.txt", b"hello \xff\xfe world")
    assert "hello" in out and "world" in out


def test_chunk_empty_returns_empty():
    assert chunk_text("") == []


def test_chunk_short_text_single_chunk():
    chunks = chunk_text("One short sentence.", chunk_size=800, overlap=100)
    assert chunks == ["One short sentence."]


def test_chunks_respect_size_limit():
    text = " ".join(f"This is sentence number {i}." for i in range(200))
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    # Allow a little slack for the overlap tail that gets prepended.
    assert all(len(c) <= 300 + 50 for c in chunks)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("hi", chunk_size=100, overlap=100)


def test_hard_cut_for_unbroken_text():
    # A single 1000-char "word" with no sentence boundaries must still be split.
    text = "x" * 1000
    chunks = chunk_text(text, chunk_size=200, overlap=20)
    assert len(chunks) >= 5
    assert all(len(c) <= 200 for c in chunks)
