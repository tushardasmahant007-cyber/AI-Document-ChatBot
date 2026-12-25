"""
ingestion.py — PDF parsing, chunking, embedding, and Qdrant upsert.

Pipeline:
  PDF bytes → pages (PyMuPDF) → chunks (RecursiveCharacterTextSplitter)
            → embeddings (Gemini embedding) → Qdrant upsert
"""

import uuid
import time
import os
import sys
import logging
from typing import Any

# Ensure project root is in sys.path
_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.abspath(os.path.join(_current_dir, ".."))
for p in [_project_root, _current_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

import pymupdf  # PyMuPDF
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

try:
    from backend.config import (
        get_google_api_key,
        COLLECTION_NAME,
        EMBEDDING_MODEL,
        EMBEDDING_DIM,
        CHUNK_SIZE,
        CHUNK_OVERLAP,
        QDRANT_PATH,
    )
except ImportError:
    from config import (
        get_google_api_key,
        COLLECTION_NAME,
        EMBEDDING_MODEL,
        EMBEDDING_DIM,
        CHUNK_SIZE,
        CHUNK_OVERLAP,
        QDRANT_PATH,
    )

logger = logging.getLogger(__name__)

# ── Singleton Qdrant client ──────────────────────────────────────────────────
_qdrant_client: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    """Return a process-level Qdrant client (in-memory by default)."""
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(QDRANT_PATH)
        ensure_collection(_qdrant_client, vector_size=EMBEDDING_DIM)
    return _qdrant_client


def ensure_collection(client: QdrantClient, vector_size: int = EMBEDDING_DIM) -> None:
    """
    Create the Qdrant collection if it does not already exist,
    or recreate it if the vector dimension does not match.
    """
    try:
        collections = client.get_collections().collections
        existing = [c.name for c in collections]

        if COLLECTION_NAME in existing:
            try:
                info = client.get_collection(COLLECTION_NAME)
                curr_size = None
                if hasattr(info, "config") and hasattr(info.config, "params"):
                    v_params = getattr(info.config.params, "vectors", None)
                    if hasattr(v_params, "size"):
                        curr_size = v_params.size
                    elif isinstance(v_params, dict) and "size" in v_params:
                        curr_size = v_params["size"]

                if curr_size and curr_size != vector_size:
                    logger.warning(
                        "Collection '%s' vector dimension mismatch: existing=%d, required=%d. Recreating collection.",
                        COLLECTION_NAME, curr_size, vector_size
                    )
                    client.delete_collection(COLLECTION_NAME)
                    existing.remove(COLLECTION_NAME)
            except Exception as e:
                logger.warning("Error inspecting existing collection config: %s", e)

        if COLLECTION_NAME not in existing:
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            logger.info("Created Qdrant collection: %s (dim=%d)", COLLECTION_NAME, vector_size)
    except Exception as exc:
        logger.warning("Error verifying/creating Qdrant collection: %s", exc)


# ── PDF parsing ──────────────────────────────────────────────────────────────

def clean_pdf_text(raw_text: str) -> str:
    """Normalize whitespace and join line-wrapped text while preserving paragraph breaks."""
    text = raw_text.replace("\x00", "").strip()
    if not text:
        return ""
    paragraphs = text.split("\n\n")
    cleaned_paragraphs = []
    for p in paragraphs:
        cleaned = " ".join(line.strip() for line in p.splitlines() if line.strip())
        if cleaned:
            cleaned_paragraphs.append(cleaned)
    return "\n\n".join(cleaned_paragraphs)


def extract_pages(file_bytes: bytes, filename: str) -> list[dict]:
    """
    Parse a PDF and return a list of page dicts.

    Returns:
        [{"page": int, "text": str, "filename": str}, ...]
    """
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    pages = []
    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            if doc.is_encrypted:
                raise ValueError(
                    f"The PDF '{filename}' is password-protected or encrypted. "
                    "Please upload an unencrypted document."
                )
            if doc.page_count == 0:
                raise ValueError(f"PDF document '{filename}' has 0 pages.")

            for page_num, page in enumerate(doc, start=1):
                text = page.get_text("text").strip()
                if not text:
                    text = page.get_text().strip()

                cleaned = clean_pdf_text(text)
                if cleaned:
                    pages.append({"page": page_num, "text": cleaned, "filename": filename})
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Could not read PDF '{filename}': {exc}") from exc

    logger.info("Extracted %d pages with text from '%s'", len(pages), filename)
    return pages


# ── Chunking ─────────────────────────────────────────────────────────────────

def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Split each page's text into overlapping chunks.

    Returns:
        [{"text": str, "filename": str, "page": int, "chunk_id": str}, ...]
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks: list[dict] = []
    for page_data in pages:
        page_chunks = splitter.split_text(page_data["text"])
        for chunk_text in page_chunks:
            cleaned = chunk_text.replace("\x00", "").strip()
            if cleaned:
                chunks.append(
                    {
                        "text": cleaned,
                        "filename": page_data["filename"],
                        "page": page_data["page"],
                        "chunk_id": str(uuid.uuid4()),
                    }
                )
    logger.info("Produced %d chunks from %d pages", len(chunks), len(pages))
    return chunks


# ── Embedding & upsert ───────────────────────────────────────────────────────

def embed_and_upsert(chunks: list[dict], client: QdrantClient) -> int:
    """
    Embed chunks in batches with Gemini embedding model and upsert into Qdrant.

    Returns:
        Number of points upserted.
    """
    if not chunks:
        return 0

    google_api_key = get_google_api_key()
    if not google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY is not configured. Please set your Google API key in "
            "Settings or the .env file before uploading documents."
        )

    embedder = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=google_api_key,
    )

    texts = [c["text"] for c in chunks]

    # Process in batches of 25 chunks to avoid API payload/rate limit issues
    BATCH_SIZE = 25
    vectors: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        batch_vectors = None
        for attempt in range(3):
            try:
                batch_vectors = embedder.embed_documents(batch)
                break
            except Exception as exc:
                if attempt == 2:
                    logger.error("Failed to embed batch %d after 3 attempts: %s", i // BATCH_SIZE, exc)
                    raise
                logger.warning(
                    "Embedding batch %d failed (attempt %d): %s. Retrying in %ds...",
                    i // BATCH_SIZE, attempt + 1, exc, attempt + 1
                )
                time.sleep(1.0 * (attempt + 1))

        if batch_vectors:
            vectors.extend(batch_vectors)

    if not vectors or not vectors[0]:
        raise ValueError("Failed to generate vector embeddings for chunks.")

    actual_dim = len(vectors[0])
    ensure_collection(client, vector_size=actual_dim)

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={
                "text": chunk["text"],
                "filename": chunk["filename"],
                "page": chunk["page"],
                "chunk_id": chunk["chunk_id"],
            },
        )
        for chunk, vec in zip(chunks, vectors)
    ]

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    logger.info("Upserted %d points into Qdrant (dimension=%d)", len(points), actual_dim)
    return len(points)


# ── Convenience entry-point ──────────────────────────────────────────────────

def ingest_pdf(file_bytes: bytes, filename: str, client: QdrantClient | None = None) -> dict[str, Any]:
    """
    Full ingestion pipeline: PDF bytes → Qdrant.

    Returns:
        {"filename": str, "pages": int, "chunks_indexed": int}
    """
    if client is None:
        client = get_qdrant_client()

    # Remove any existing points for this filename to prevent duplicate chunks on re-upload
    try:
        delete_indexed_file(filename, client)
    except Exception as exc:
        logger.debug("No previous chunks to remove for '%s': %s", filename, exc)

    pages = extract_pages(file_bytes, filename)
    if not pages:
        raise ValueError(
            f"No extractable text was found in '{filename}'. "
            "The PDF may be an image-only scan without an OCR text layer."
        )

    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError(
            f"No text chunks could be generated from '{filename}'."
        )

    count = embed_and_upsert(chunks, client)
    return {"filename": filename, "pages": len(pages), "chunks_indexed": count}


# ── Utility: document management ─────────────────────────────────────────────

def list_indexed_files(client: QdrantClient) -> list[str]:
    """Return unique filenames stored in the Qdrant collection."""
    ensure_collection(client)
    try:
        result = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=1000,
            with_payload=True,
            with_vectors=False,
        )
        filenames = {point.payload.get("filename", "") for point in result[0] if point.payload}
        return sorted([f for f in filenames if f])
    except Exception as exc:
        logger.warning("Error scrolling Qdrant collection: %s", exc)
        return []


def delete_indexed_file(filename: str, client: QdrantClient) -> bool:
    """Delete all chunks belonging to a specific filename from Qdrant."""
    ensure_collection(client)
    try:
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="filename",
                        match=MatchValue(value=filename),
                    )
                ]
            ),
        )
        logger.info("Deleted document '%s' from Qdrant", filename)
        return True
    except Exception as exc:
        logger.exception("Failed to delete document '%s': %s", filename, exc)
        raise


def clear_all_indexed_files(client: QdrantClient) -> bool:
    """Clear all documents by recreating the collection."""
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    ensure_collection(client)
    logger.info("Cleared all documents from Qdrant")
    return True
