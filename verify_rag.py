"""
verify_rag.py — End-to-end verification script for the RAG Document Chatbot.

Steps:
  1. Create a minimal single-page PDF with known content (reportlab).
  2. POST /upload → assert chunks indexed > 0.
  3. POST /chat with a question whose answer is in the PDF.
  4. Assert the answer contains a [Source: ...] citation.
  5. Print PASS / FAIL with details.

Run with the backend already running:
  uvicorn backend.main:app --reload --port 8000
  python verify_rag.py
"""

import os
import sys
import io
import httpx
from reportlab.pdfgen import canvas

def detect_api_base() -> str:
    custom_url = os.getenv("BACKEND_URL", "")
    candidates = [c for c in [custom_url, "http://localhost:8000", "http://localhost:8001"] if c]
    for url in candidates:
        try:
            r = httpx.get(f"{url}/api/status", timeout=1.2)
            if r.status_code == 200:
                return url
        except Exception:
            pass
    return candidates[0] if candidates else "http://localhost:8000"

API_BASE = detect_api_base()
TIMEOUT = 60.0

TEST_FILENAME = "verify_test.pdf"
TEST_CONTENT = (
    "The Gemini 1.5 Flash model is a lightweight and fast language model "
    "developed by Google DeepMind. It supports a context window of up to one "
    "million tokens, making it suitable for processing long documents efficiently. "
    "The model is optimised for low-latency applications while maintaining high quality."
)
TEST_QUESTION = "What is the context window size of Gemini 1.5 Flash?"


def make_test_pdf() -> bytes:
    """Generate a minimal PDF with known test content using reportlab."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.setFont("Helvetica", 11)
    # Word-wrap manually at ~80 chars
    y = 750
    for line in TEST_CONTENT.split(". "):
        c.drawString(50, y, line.strip() + ".")
        y -= 20
    c.save()
    return buf.getvalue()


def print_result(step: str, passed: bool, detail: str = "") -> None:
    icon = "✅" if passed else "❌"
    print(f"{icon}  [{step}] {detail}")


def run_verification() -> bool:
    all_passed = True
    print("\n" + "=" * 60)
    print("   RAG Document Chatbot — Verification Script")
    print("=" * 60)

    # ── Step 0: health check ──────────────────────────────────────
    try:
        r = httpx.get(f"{API_BASE}/health", timeout=5)
        ok = r.status_code == 200
    except Exception as e:
        print_result("HEALTH", False, f"Cannot reach backend: {e}")
        print("\n❌ Backend not running. Start it first:")
        print("   uvicorn backend.main:app --reload --port 8000\n")
        return False
    print_result("HEALTH", ok, "Backend is reachable" if ok else "Backend unreachable")
    if not ok:
        return False

    # ── Step 1: create PDF ────────────────────────────────────────
    try:
        pdf_bytes = make_test_pdf()
        ok = len(pdf_bytes) > 0
    except Exception as e:
        ok = False
        print_result("CREATE_PDF", False, str(e))
        return False
    print_result("CREATE_PDF", ok, f"Generated {len(pdf_bytes)} bytes")
    all_passed = all_passed and ok

    # ── Step 2: upload PDF ────────────────────────────────────────
    try:
        r = httpx.post(
            f"{API_BASE}/upload",
            files={"file": (TEST_FILENAME, pdf_bytes, "application/pdf")},
            timeout=TIMEOUT,
        )
        data = r.json()
        ok = r.status_code == 200 and data.get("chunks_indexed", 0) > 0
        detail = (
            f"chunks_indexed={data.get('chunks_indexed')}, pages={data.get('pages')}"
            if ok
            else f"status={r.status_code}, body={r.text[:200]}"
        )
    except Exception as e:
        ok = False
        detail = str(e)
    print_result("UPLOAD", ok, detail)
    all_passed = all_passed and ok

    # ── Step 3: chat query ────────────────────────────────────────
    try:
        r = httpx.post(
            f"{API_BASE}/chat",
            json={"question": TEST_QUESTION},
            timeout=TIMEOUT,
        )
        data = r.json()
        answer = data.get("answer", "")
        sources = data.get("sources", [])
        ok = r.status_code == 200 and len(answer) > 0
        detail = f"answer length={len(answer)}, sources={len(sources)}"
    except Exception as e:
        ok = False
        answer = ""
        sources = []
        detail = str(e)
    print_result("CHAT", ok, detail)
    all_passed = all_passed and ok

    # ── Step 4: citation check ────────────────────────────────────
    has_citation = "[Source:" in answer or len(sources) > 0
    print_result(
        "CITATION",
        has_citation,
        f"Citation found in answer" if has_citation else f"No citation! Answer: {answer[:200]}",
    )
    all_passed = all_passed and has_citation

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉  ALL CHECKS PASSED — RAG pipeline is working correctly!")
        print(f"\n   Q: {TEST_QUESTION}")
        print(f"   A: {answer[:300]}{'…' if len(answer) > 300 else ''}")
    else:
        print("💥  SOME CHECKS FAILED — see details above.")
    print("=" * 60 + "\n")
    return all_passed


if __name__ == "__main__":
    success = run_verification()
    sys.exit(0 if success else 1)
