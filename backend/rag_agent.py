"""
rag_agent.py — LangGraph RAG workflow.

Graph:
  START → retrieve → synthesize → END

State:
  question   : user question
  context    : top-K retrieved chunks with metadata
  answer     : grounded answer with citations
  llm_provider: which LLM backend was used ("gemini" | "groq")

LLM Selection:
  1. Tries Google Gemini 1.5 Flash (primary).
  2. Falls back to Groq llama-3.1-8b-instant if Gemini is unavailable
     (missing key, quota exceeded, auth error, etc.).
"""

import os
import sys
import logging
from typing import TypedDict, Literal

# Ensure project root is in sys.path
_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.abspath(os.path.join(_current_dir, ".."))
for p in [_project_root, _current_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.schema import HumanMessage, SystemMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from qdrant_client import QdrantClient

try:
    from backend.config import (
        get_google_api_key,
        get_groq_api_key,
        COLLECTION_NAME,
        EMBEDDING_MODEL,
        LLM_MODEL,
        GROQ_MODEL,
        TOP_K,
    )
except ImportError:
    from config import (
        get_google_api_key,
        get_groq_api_key,
        COLLECTION_NAME,
        EMBEDDING_MODEL,
        LLM_MODEL,
        GROQ_MODEL,
        TOP_K,
    )

logger = logging.getLogger(__name__)

# ── State definition ─────────────────────────────────────────────────────────

class RAGState(TypedDict):
    question: str
    context: list[dict]       # each dict: {text, filename, page, score}
    answer: str
    llm_provider: str         # "gemini" | "groq" | "none"


# ── LLM Factory with automatic fallback ──────────────────────────────────────

_GEMINI_AUTH_ERRORS = (
    "api key",
    "api_key",
    "invalid",
    "quota",
    "permission",
    "disabled",
    "not found",
    "unauthenticated",
    "403",
    "401",
)

_cached_llm: object | None = None
_cached_provider: str = ""
_embedder: GoogleGenerativeAIEmbeddings | None = None


def reset_llm_cache() -> None:
    """Clear cached LLM and embedder instances so updated keys take effect immediately."""
    global _cached_llm, _cached_provider, _embedder
    _cached_llm = None
    _cached_provider = ""
    _embedder = None
    logger.info("Cleared LLM and Embedder cache.")


def _build_gemini():
    """Instantiate Gemini chat model. Raises if key is absent."""
    google_key = get_google_api_key()
    if not google_key:
        raise ValueError("GOOGLE_API_KEY is not set.")
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=google_key,
        temperature=0.1,
    )


def _build_groq():
    """Instantiate Groq chat model. Raises if key is absent."""
    groq_key = get_groq_api_key()
    if not groq_key:
        raise ValueError("GROQ_API_KEY is not set.")
    from langchain_groq import ChatGroq  # noqa: PLC0415
    return ChatGroq(
        model=GROQ_MODEL,
        groq_api_key=groq_key,
        temperature=0.1,
    )


def _probe_llm(llm, provider: str) -> bool:
    """
    Send a minimal 1-token probe to verify the key actually works.
    Returns True if successful, logs and returns False on auth errors.
    """
    try:
        llm.invoke([HumanMessage(content="Hi")])
        logger.info("LLM probe OK — provider: %s", provider)
        return True
    except Exception as exc:
        logger.warning("LLM probe failed for %s: %s", provider, exc)
        return False


def get_llm() -> tuple[object, str]:
    """
    Return (llm_instance, provider_name).

    Resolution order:
      1. Return cached instance if already resolved.
      2. Try Gemini (GOOGLE_API_KEY present → probe).
      3. Fall back to Groq (GROQ_API_KEY present → probe).
      4. Raise RuntimeError if neither works.
    """
    global _cached_llm, _cached_provider

    if _cached_llm is not None:
        return _cached_llm, _cached_provider

    attempts: list[str] = []
    google_key = get_google_api_key()
    groq_key = get_groq_api_key()

    # ── Attempt 1: Gemini ────────────────────────────────────────────────────
    if google_key:
        try:
            gemini = _build_gemini()
            if _probe_llm(gemini, "gemini"):
                _cached_llm, _cached_provider = gemini, "gemini"
                logger.info("Active LLM: Gemini (%s)", LLM_MODEL)
                return _cached_llm, _cached_provider
            attempts.append("Gemini: probe failed (key may be invalid or quota exceeded)")
        except Exception as exc:
            attempts.append(f"Gemini: {exc}")
            logger.warning("Gemini initialisation failed: %s — trying Groq fallback.", exc)
    else:
        attempts.append("Gemini: GOOGLE_API_KEY not set")

    # ── Attempt 2: Groq ──────────────────────────────────────────────────────
    if groq_key:
        try:
            groq_llm = _build_groq()
            if _probe_llm(groq_llm, "groq"):
                _cached_llm, _cached_provider = groq_llm, "groq"
                logger.info("Active LLM: Groq (%s)", GROQ_MODEL)
                return _cached_llm, _cached_provider
            attempts.append("Groq: probe failed (key may be invalid)")
        except Exception as exc:
            attempts.append(f"Groq: {exc}")
            logger.error("Groq initialisation failed: %s", exc)
    else:
        attempts.append("Groq: GROQ_API_KEY not set")

    # ── Both failed ──────────────────────────────────────────────────────────
    summary = " | ".join(attempts)
    raise RuntimeError(
        f"No LLM provider is available. Please configure your GOOGLE_API_KEY or "
        f"GROQ_API_KEY in the Settings dialog or .env file.\nDetails: {summary}"
    )


# ── Embedder (Gemini only) ───────────────────────────────────────────────────

def _get_embedder() -> GoogleGenerativeAIEmbeddings:
    global _embedder
    if _embedder is None:
        google_key = get_google_api_key()
        if not google_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is required for embeddings. "
                "Please configure your Google API key in Settings or .env file."
            )
        _embedder = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=google_key,
        )
    return _embedder


# ── Node 1: Retrieve ──────────────────────────────────────────────────────────

def retrieve(state: RAGState, qdrant_client: QdrantClient) -> dict:
    """Embed the question and fetch top-K similar chunks from Qdrant."""
    try:
        from backend.ingestion import ensure_collection
    except ImportError:
        from ingestion import ensure_collection

    question = state["question"]
    query_vector = _get_embedder().embed_query(question)
    ensure_collection(qdrant_client, vector_size=len(query_vector))

    hits = []
    try:
        # Support both QdrantClient.query_points (qdrant-client >= 1.10) and legacy .search
        if hasattr(qdrant_client, "query_points"):
            res = qdrant_client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                limit=TOP_K,
                with_payload=True,
            )
            hits = getattr(res, "points", [])
        elif hasattr(qdrant_client, "search"):
            hits = qdrant_client.search(
                collection_name=COLLECTION_NAME,
                query_vector=query_vector,
                limit=TOP_K,
                with_payload=True,
            )
    except Exception as exc:
        logger.warning("Error querying Qdrant points: %s", exc)
        hits = []

    context = []
    seen_snippets = set()

    for hit in hits:
        payload = hit.payload or {}
        text = (payload.get("text") or "").strip()
        score = round(float(getattr(hit, "score", 0.0)), 4)

        if not text:
            continue

        # Deduplicate chunks that contain near-identical text
        fingerprint = " ".join(text.split()[:15]).lower()
        if fingerprint and fingerprint in seen_snippets:
            continue
        seen_snippets.add(fingerprint)

        context.append(
            {
                "text": text,
                "filename": payload.get("filename", "unknown"),
                "page": payload.get("page", 0),
                "score": score,
            }
        )

    logger.info("Retrieved %d unique relevant chunks for question: '%s'", len(context), question)
    return {"context": context}


# ── Node 2: Synthesize ────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an intelligent, helpful document assistant (DocuMind RAG).
Your goal is to answer the user's questions accurately and informatively based on the document excerpts provided below.

Rules:
1. Base your answer on the provided document excerpts. You may summarize, explain, and connect information from different excerpts to directly answer the question.
2. For every factual claim or specific detail taken from the text, append the citation in this exact format:
   [Source: <filename>, Page: <page_number>]
3. If the user asks for a summary, main points, or overview, synthesize a structured summary using the available excerpts.
4. If the user greets you or asks general conversational questions (e.g. "hi", "what can you do?"), reply politely and explain that you are ready to answer questions about their uploaded documents.
5. If the provided excerpts genuinely do not contain information related to the question, state:
   "The provided documents do not contain this information." and briefly mention what topics the document does discuss.
6. Be concise, clear, and well-structured.

--- DOCUMENT EXCERPTS ---
{context_block}
--- END EXCERPTS ---
"""


def synthesize(state: RAGState) -> dict:
    """
    Generate a grounded answer using the best available LLM (Gemini → Groq).
    The provider name is recorded in state for transparency.
    """
    context = state["context"]
    question = state["question"]

    if not context:
        return {
            "answer": "The provided documents do not contain this information.",
            "llm_provider": "none",
        }

    # Build context block
    context_block = "\n\n".join(
        f"[Excerpt {i+1} | File: {c['filename']} | Page: {c['page']}]\n{c['text']}"
        for i, c in enumerate(context)
    )

    system_msg = SystemMessage(content=SYSTEM_PROMPT.format(context_block=context_block))
    human_msg = HumanMessage(content=f"Question: {question}")

    llm, provider = get_llm()
    response = llm.invoke([system_msg, human_msg])
    answer = response.content.strip()

    logger.info("Synthesized answer via %s (%d chars)", provider, len(answer))
    return {"answer": answer, "llm_provider": provider}


# ── Graph builder ─────────────────────────────────────────────────────────────

def build_rag_graph(qdrant_client: QdrantClient) -> object:
    """
    Compile and return the LangGraph RAG graph.
    The qdrant_client is bound via closure into the retrieve node.
    """
    graph = StateGraph(RAGState)

    # Bind qdrant_client into retrieve via a closure
    def _retrieve(state: RAGState) -> dict:
        return retrieve(state, qdrant_client)

    graph.add_node("retrieve", _retrieve)
    graph.add_node("synthesize", synthesize)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()


# ── Public query function ─────────────────────────────────────────────────────

def run_rag(question: str, qdrant_client: QdrantClient) -> dict:
    """
    Run the RAG workflow for a given question.

    Returns:
        {
            "answer": str,
            "sources": [{"filename": str, "page": int, "text": str, "score": float}],
            "llm_provider": str,   # "gemini" | "groq"
        }
    """
    app = build_rag_graph(qdrant_client)
    final_state = app.invoke(
        {"question": question, "context": [], "answer": "", "llm_provider": ""}
    )
    return {
        "answer": final_state["answer"],
        "sources": final_state["context"],
        "llm_provider": final_state.get("llm_provider", "unknown"),
    }
