"""
config.py — Shared settings for the RAG Document Chatbot.
All tuneable parameters live here so every module imports from one place.
"""

import os
import sys
from dotenv import load_dotenv

# Ensure project root is in sys.path
_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.abspath(os.path.join(_current_dir, ".."))
for p in [_project_root, _current_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Load .env from project root or current directory
_env_root = os.path.join(_project_root, ".env")
_env_local = os.path.join(_current_dir, ".env")
if os.path.exists(_env_root):
    load_dotenv(dotenv_path=_env_root)
elif os.path.exists(_env_local):
    load_dotenv(dotenv_path=_env_local)
else:
    load_dotenv()

# ── Google API ──────────────────────────────────────────────────────────────
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")

# ── Groq API (fallback LLM) ──────────────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
# Supported fast Groq models: openai/gpt-oss-20b, qwen/qwen3.8-27b
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# ── Qdrant ──────────────────────────────────────────────────────────────────
COLLECTION_NAME: str = "rag_documents"
QDRANT_PATH: str = ":memory:"          # Switch to "./qdrant_data" for persistence

# ── Embedding model ─────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "3072"))               # gemini-embedding-001 dimension

# ── LLM ─────────────────────────────────────────────────────────────────────
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")

# ── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 1200
CHUNK_OVERLAP: int = 200

# ── Retrieval ────────────────────────────────────────────────────────────────
TOP_K: int = 6


# ── Dynamic accessors & persistence ──────────────────────────────────────────

def get_google_api_key() -> str:
    """Return the current Google API key from environment or config."""
    return (os.getenv("GOOGLE_API_KEY") or GOOGLE_API_KEY or "").strip()


def get_groq_api_key() -> str:
    """Return the current Groq API key from environment or config."""
    return (os.getenv("GROQ_API_KEY") or GROQ_API_KEY or "").strip()


def update_api_keys(
    google_key: str | None = None,
    groq_key: str | None = None,
    persist: bool = True,
) -> dict[str, bool]:
    """
    Update API keys in memory and optionally persist them to the root .env file.
    """
    global GOOGLE_API_KEY, GROQ_API_KEY

    if google_key is not None:
        GOOGLE_API_KEY = google_key.strip()
        os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

    if groq_key is not None:
        GROQ_API_KEY = groq_key.strip()
        os.environ["GROQ_API_KEY"] = GROQ_API_KEY

    if persist:
        env_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", ".env")
        )
        lines: list[str] = []
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

        key_map: dict[str, str] = {}
        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                k, v = stripped.split("=", 1)
                key_map[k.strip()] = v.strip()

        if google_key is not None:
            key_map["GOOGLE_API_KEY"] = google_key.strip()
        if groq_key is not None:
            key_map["GROQ_API_KEY"] = groq_key.strip()
        key_map.setdefault("GROQ_MODEL", GROQ_MODEL)

        with open(env_path, "w", encoding="utf-8") as f:
            f.write("# RAG Document Chatbot Configuration\n")
            for k, v in key_map.items():
                f.write(f"{k}={v}\n")

    return {
        "google_key_set": bool(get_google_api_key()),
        "groq_key_set": bool(get_groq_api_key()),
    }

