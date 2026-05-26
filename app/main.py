"""FastAPI application: routes, dependency wiring, and lifespan setup.

Run locally with:
    uvicorn app.main:app --reload

Then open http://localhost:8000 for the web UI, or
http://localhost:8000/docs for the auto-generated OpenAPI explorer.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from . import __version__
from .config import Settings, get_settings
from .embeddings import Embedder
from .ingestion import UnsupportedFileType
from .llm import ChatLLM
from .rag import RAGService
from .schemas import (
    AskRequest,
    AskResponse,
    DocumentInfo,
    IngestResponse,
    StatsResponse,
)
from .vectorstore import VectorStore

STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


@lru_cache
def get_store() -> VectorStore:
    """Singleton vector store, persisted to disk."""
    return VectorStore(get_settings().index_path)


@lru_cache
def get_embedder() -> Embedder:
    """Singleton embedder — reuses the OpenAI client's connection pool."""
    return Embedder(get_settings())


@lru_cache
def get_llm() -> ChatLLM:
    """Singleton chat client — reuses the OpenAI client's connection pool."""
    return ChatLLM(get_settings())


def get_rag(
    settings: Settings = Depends(get_settings),
    store: VectorStore = Depends(get_store),
) -> RAGService:
    if not settings.openai_api_key:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY is not set. Add it to your .env file.",
        )
    return RAGService(settings, store, get_embedder(), get_llm())


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the store on startup so the first request isn't slow.
    get_store()
    yield


app = FastAPI(
    title="AskDocs",
    version=__version__,
    description="A small RAG document Q&A service: upload documents, ask "
    "questions, get cited answers.",
    lifespan=lifespan,
)


@app.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/documents", response_model=IngestResponse, tags=["documents"])
async def upload_document(
    file: UploadFile = File(...),
    rag: RAGService = Depends(get_rag),
) -> IngestResponse:
    """Upload and index a .pdf, .txt, or .md file."""
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB).")
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")

    filename = file.filename or "upload"
    try:
        document_id, chunks_added = rag.ingest(filename, data)
    except UnsupportedFileType as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return IngestResponse(
        document_id=document_id,
        filename=filename,
        chunks_added=chunks_added,
    )


@app.post("/ask", response_model=AskResponse, tags=["qa"])
def ask(req: AskRequest, rag: RAGService = Depends(get_rag)) -> AskResponse:
    """Ask a question; get an answer grounded in the indexed documents."""
    return rag.ask(req.question, top_k=req.top_k)


@app.get("/documents", response_model=StatsResponse, tags=["documents"])
def list_documents(store: VectorStore = Depends(get_store)) -> StatsResponse:
    docs = [DocumentInfo(**d) for d in store.documents()]
    return StatsResponse(documents=len(docs), chunks=store.chunk_count, docs=docs)


@app.delete("/documents/{document_id}", tags=["documents"])
def delete_document(document_id: str, store: VectorStore = Depends(get_store)) -> JSONResponse:
    removed = store.delete_document(document_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return JSONResponse({"document_id": document_id, "chunks_removed": removed})
