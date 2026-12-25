"""
run.py — Startup script for DocuMind RAG.

Usage:
  python run.py
"""

import os
import sys
import socket
import logging

# Ensure project root is in PYTHONPATH
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.config import (
    get_google_api_key,
    get_groq_api_key,
    EMBEDDING_MODEL,
    LLM_MODEL,
    GROQ_MODEL,
)

def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Check if a local port is already in use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return False
        except OSError:
            return True


def find_available_port(preferred_port: int = 8000) -> int:
    """Return preferred_port if free, otherwise find the next available port."""
    if not is_port_in_use(preferred_port):
        return preferred_port
    for port in [8001, 8002, 8080]:
        if not is_port_in_use(port):
            return port
    return preferred_port


def main():
    google_key = get_google_api_key()
    groq_key = get_groq_api_key()

    preferred = int(os.getenv("PORT", "8000"))
    port = find_available_port(preferred)

    print("\n" + "=" * 62)
    print("   📚 DocuMind RAG — Document Intelligence Platform")
    print("=" * 62)
    print(f"   🌐 Web Application : http://localhost:{port}")
    print(f"   📑 API Docs        : http://localhost:{port}/docs")
    print("-" * 62)
    print(f"   🔵 Google API Key  : {'Configured ✅ (' + LLM_MODEL + ')' if google_key else 'Missing ⚠️ (Set in Web UI or .env)'}")
    print(f"   🟠 Groq API Key    : {'Configured ✅ (' + GROQ_MODEL + ')' if groq_key else 'Not set (Optional fallback)'}")
    print(f"   📐 Embeddings Model: {EMBEDDING_MODEL}")
    if port != preferred:
        print(f"   ⚠️ Port {preferred} was in use; automatically selected port {port}")
    print("=" * 62 + "\n")

    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port, reload=True)


if __name__ == "__main__":
    main()

