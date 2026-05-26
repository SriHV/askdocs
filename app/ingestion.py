"""Turn raw uploaded bytes into clean, overlapping text chunks.

This module is deliberately dependency-light and pure-Python so it can be unit
tested without any network access or API keys. That separation — keeping the
"thinking" parts testable and the "calling OpenAI" parts thin — is a habit worth
forming when you build AI apps.
"""

from __future__ import annotations

import io
import re

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class UnsupportedFileType(ValueError):
    """Raised when a file extension is not one we know how to parse."""


def extract_text(filename: str, data: bytes) -> str:
    """Extract plain text from a supported file type.

    Args:
        filename: Original filename, used only to detect the extension.
        data: Raw file bytes.

    Returns:
        Best-effort plain text content.
    """
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(
            f"Unsupported file type {ext!r}. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if ext == ".pdf":
        return _extract_pdf(data)
    # .txt / .md
    return data.decode("utf-8", errors="replace")


def _extract_pdf(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def normalize(text: str) -> str:
    """Collapse excessive whitespace while preserving paragraph breaks."""
    # Normalise line endings, collapse 3+ newlines to a paragraph break,
    # and squeeze runs of spaces/tabs.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[str]:
    """Split text into overlapping chunks of roughly ``chunk_size`` characters.

    We try to break on paragraph and sentence boundaries so chunks stay
    semantically coherent, then fall back to a hard character cut for very long
    runs. Overlap preserves context that would otherwise be severed at a
    boundary, which improves retrieval quality.

    Args:
        text: Normalised input text.
        chunk_size: Target maximum characters per chunk.
        overlap: Characters of overlap carried between consecutive chunks.

    Returns:
        A list of non-empty chunk strings.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = normalize(text)
    if not text:
        return []

    # Split into sentence-ish units we can greedily pack into chunks.
    units = _split_units(text)

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= chunk_size:
            current = f"{current} {unit}"
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail} {unit}".strip() if tail else unit

    if current:
        chunks.append(current)

    # Hard-cut any chunk that is still too large (e.g. a giant unbroken token).
    return _enforce_max(chunks, chunk_size, overlap)


def _split_units(text: str) -> list[str]:
    units: list[str] = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        # Split on sentence terminators followed by whitespace.
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        units.extend(s.strip() for s in sentences if s.strip())
    return units


def _enforce_max(chunks: list[str], chunk_size: int, overlap: int) -> list[str]:
    out: list[str] = []
    for chunk in chunks:
        if len(chunk) <= chunk_size:
            out.append(chunk)
            continue
        step = chunk_size - overlap
        for start in range(0, len(chunk), step):
            piece = chunk[start : start + chunk_size].strip()
            if piece:
                out.append(piece)
    return out
