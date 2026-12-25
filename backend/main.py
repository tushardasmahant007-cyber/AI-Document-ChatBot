"""
main.py — FastAPI application for the RAG Document Chatbot.

Endpoints:
  GET    /             — Serves the modern Single Page Web Application
  GET    /health       — Liveness check
  GET    /api/status   — System configuration, key status, and document statistics
  POST   /api/config/keys — Runtime API key configuration and testing
  GET    /files        — List indexed filenames
  POST   /upload       — Upload & index a PDF
  DELETE /files/{name} — Delete a specific PDF from vector store
  DELETE /files        — Clear all indexed documents
  POST   /chat         — Ask a question, get grounded answer + citations
"""

import os
import sys
import logging
from contextlib import asynccontextmanager

# Ensure project root is always in sys.path
_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.abspath(os.path.join(_current_dir, ".."))
for p in [_project_root, _current_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

try:
    from backend.config import (
        get_google_api_key,
        get_groq_api_key,
        update_api_keys,
        EMBEDDING_MODEL,
        LLM_MODEL,
        GROQ_MODEL,
        TOP_K,
        QDRANT_PATH,
    )
    from backend.ingestion import (
        get_qdrant_client,
        ingest_pdf,
        list_indexed_files,
        delete_indexed_file,
        clear_all_indexed_files,
    )
    from backend.rag_agent import run_rag, reset_llm_cache
except ImportError:
    from config import (
        get_google_api_key,
        get_groq_api_key,
        update_api_keys,
        EMBEDDING_MODEL,
        LLM_MODEL,
        GROQ_MODEL,
        TOP_K,
        QDRANT_PATH,
    )
    from ingestion import (
        get_qdrant_client,
        ingest_pdf,
        list_indexed_files,
        delete_indexed_file,
        clear_all_indexed_files,
    )
    from rag_agent import run_rag, reset_llm_cache

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))


# ── App lifecycle ─────────────────────────────────────────────────────────────

def get_client():
    """Return Qdrant client safely with lazy initialization fallback."""
    if not hasattr(app.state, "qdrant") or app.state.qdrant is None:
        app.state.qdrant = get_qdrant_client()
    return app.state.qdrant


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise Qdrant client on startup."""
    logger.info("Initialising Qdrant client…")
    app.state.qdrant = get_qdrant_client()
    logger.info("Qdrant ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="RAG Document Chatbot API",
    description="Upload PDFs, ask questions, get grounded answers with page citations.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response schemas ────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str


class SourceChunk(BaseModel):
    filename: str
    page: int
    text: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    llm_provider: str = "unknown"   # "gemini" | "groq" | "unknown"


class UploadResponse(BaseModel):
    filename: str
    pages: int
    chunks_indexed: int
    message: str


class ConfigKeysRequest(BaseModel):
    google_api_key: str | None = None
    groq_api_key: str | None = None
    persist: bool = True


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["system"])
async def health():
    return {"status": "ok"}


@app.get("/api/status", tags=["system"])
async def get_system_status():
    """Return backend status, configured keys, document stats, and active models."""
    client = get_client()
    files = list_indexed_files(client)
    google_key = get_google_api_key()
    groq_key = get_groq_api_key()


    return {
        "status": "ok",
        "google_api_key_configured": bool(google_key),
        "groq_api_key_configured": bool(groq_key),
        "google_key_preview": (f"{google_key[:4]}...{google_key[-4:]}") if len(google_key) >= 8 else "",
        "groq_key_preview": (f"{groq_key[:4]}...{groq_key[-4:]}") if len(groq_key) >= 8 else "",
        "files_count": len(files),
        "files": files,
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": LLM_MODEL,
        "groq_model": GROQ_MODEL,
        "top_k": TOP_K,
        "storage": "in-memory" if QDRANT_PATH == ":memory:" else "persistent",
    }


@app.post("/api/config/keys", tags=["system"])
async def configure_keys(req: ConfigKeysRequest):
    """Update API keys at runtime and invalidate cached LLM instances."""
    res = update_api_keys(
        google_key=req.google_api_key,
        groq_key=req.groq_api_key,
        persist=req.persist,
    )
    reset_llm_cache()
    return {
        "status": "ok",
        "message": "API keys updated successfully.",
        **res,
    }


@app.get("/files", tags=["documents"])
async def list_files():
    """Return all filenames that have been indexed into Qdrant."""
    client = get_client()
    files = list_indexed_files(client)
    return {"files": files, "count": len(files)}


@app.delete("/files/{filename}", tags=["documents"])
async def delete_file(filename: str):
    """Delete a document from Qdrant by filename."""
    client = get_client()
    try:
        delete_indexed_file(filename, client)
        remaining = list_indexed_files(client)
        return {"status": "ok", "deleted": filename, "remaining_files": remaining}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {exc}") from exc


@app.delete("/files", tags=["documents"])
async def clear_files():
    """Clear all documents from Qdrant."""
    client = get_client()
    try:
        clear_all_indexed_files(client)
        return {"status": "ok", "message": "All indexed documents cleared."}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to clear documents: {exc}") from exc


@app.post("/upload", response_model=UploadResponse, tags=["documents"])
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF, parse it, chunk it, embed it, and store in Qdrant.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    client = get_client()
    try:
        result = ingest_pdf(file_bytes, file.filename, client=client)
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err)) from val_err
    except Exception as exc:
        logger.exception("Ingestion failed for '%s'", file.filename)
        raise HTTPException(status_code=500, detail=f"Ingestion error: {exc}") from exc

    return UploadResponse(
        filename=result["filename"],
        pages=result["pages"],
        chunks_indexed=result["chunks_indexed"],
        message=f"Successfully indexed {result['chunks_indexed']} chunks from {result['pages']} pages.",
    )


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(request: ChatRequest):
    """
    Run the LangGraph RAG workflow and return a grounded answer + citations.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    client = get_client()

    # Check if any documents are indexed
    files = list_indexed_files(client)
    if not files:
        return ChatResponse(
            answer="No documents have been indexed yet. Please upload a PDF first.",
            sources=[],
            llm_provider="none",
        )

    try:
        result = run_rag(request.question, client)
    except RuntimeError as r_err:
        logger.warning("LLM configuration error: %s", r_err)
        raise HTTPException(status_code=400, detail=str(r_err)) from r_err
    except Exception as exc:
        logger.exception("RAG query failed")
        raise HTTPException(status_code=500, detail=f"RAG error: {exc}") from exc

    sources = [SourceChunk(**s) for s in result["sources"]]
    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        llm_provider=result.get("llm_provider", "unknown"),
    )


# ── Mount Static Frontend & Serve Single Page App ────────────────────────────

if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    @app.get("/", tags=["ui"])
    async def serve_index():
        index_file = os.path.join(frontend_dir, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file)
        return {"status": "Frontend directory found, but index.html is missing."}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    logger.info("Starting DocuMind RAG server on port %d...", port)
    app_str = "backend.main:app" if os.path.exists("backend") else "main:app"
    uvicorn.run(app_str, host="0.0.0.0", port=port, reload=True)
