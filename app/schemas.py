"""Pydantic request/response models — the public contract of the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    document_id: str = Field(..., description="Stable id assigned to the document.")
    filename: str
    chunks_added: int = Field(..., description="Number of chunks indexed.")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["What is the refund policy?"])
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Override how many chunks to retrieve for this question.",
    )


class Citation(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float = Field(..., description="Cosine similarity to the question (0 to 1).")
    snippet: str = Field(..., description="The retrieved text used as context.")


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    chunks: int


class StatsResponse(BaseModel):
    documents: int
    chunks: int
    docs: list[DocumentInfo]
