"""
app.py — Streamlit UI for the RAG Document Chatbot.

Layout:
  Left column  (30%): PDF uploader + indexed file list
  Right column (70%): Chat interface with citation expanders
"""

import os
import streamlit as st
import httpx
import time

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Constants & Port Auto-detection ───────────────────────────────────────────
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
TIMEOUT = 120.0


# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Global font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* App background */
.stApp { background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%); }

/* Header */
.app-header {
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 24px;
    box-shadow: 0 8px 32px rgba(124,58,237,0.3);
}
.app-header h1 { color: white; margin: 0; font-size: 1.8rem; font-weight: 700; }
.app-header p  { color: rgba(255,255,255,0.75); margin: 4px 0 0; font-size: 0.95rem; }

/* Panel cards */
.panel-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 20px;
    height: 100%;
    backdrop-filter: blur(10px);
}

/* File badge */
.file-badge {
    background: rgba(124,58,237,0.15);
    border: 1px solid rgba(124,58,237,0.35);
    border-radius: 8px;
    padding: 6px 12px;
    margin: 4px 0;
    color: #c4b5fd;
    font-size: 0.82rem;
    font-weight: 500;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Citation badge */
.citation-badge {
    display: inline-block;
    background: linear-gradient(90deg, #7c3aed22, #2563eb22);
    border: 1px solid #7c3aed55;
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 0.78rem;
    color: #a78bfa;
    margin: 2px 3px;
    font-weight: 500;
}

/* Chat container */
.chat-container {
    max-height: 520px;
    overflow-y: auto;
    padding-right: 4px;
}

/* Score pill */
.score-pill {
    background: rgba(37,99,235,0.2);
    border-radius: 999px;
    padding: 1px 8px;
    font-size: 0.72rem;
    color: #93c5fd;
}

/* Divider */
.section-divider { border-top: 1px solid rgba(255,255,255,0.08); margin: 16px 0; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


# ── Helper functions ──────────────────────────────────────────────────────────

def check_api() -> bool:
    try:
        r = httpx.get(f"{API_BASE}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def get_system_status() -> dict:
    try:
        r = httpx.get(f"{API_BASE}/api/status", timeout=3)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {}


def fetch_files() -> list[str]:
    try:
        r = httpx.get(f"{API_BASE}/files", timeout=5)
        if r.status_code == 200:
            return r.json().get("files", [])
    except Exception:
        pass
    return []


def upload_pdf(file_bytes: bytes, filename: str) -> tuple[dict | None, str | None]:
    try:
        r = httpx.post(
            f"{API_BASE}/upload",
            files={"file": (filename, file_bytes, "application/pdf")},
            timeout=TIMEOUT,
        )
        if r.status_code == 200:
            return r.json(), None
        err = r.json().get("detail", r.text)
        return None, err
    except Exception as e:
        return None, str(e)


def delete_file(filename: str) -> bool:
    try:
        r = httpx.delete(f"{API_BASE}/files/{filename}", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def clear_all_files() -> bool:
    try:
        r = httpx.delete(f"{API_BASE}/files", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def ask_question(question: str) -> tuple[dict | None, str | None]:
    try:
        r = httpx.post(
            f"{API_BASE}/chat",
            json={"question": question},
            timeout=TIMEOUT,
        )
        if r.status_code == 200:
            return r.json(), None
        err = r.json().get("detail", r.text)
        return None, err
    except Exception as e:
        return None, str(e)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <h1>📚 RAG Document Chatbot</h1>
  <p>Upload PDFs → Ask questions → Get grounded answers with page citations</p>
</div>
""", unsafe_allow_html=True)

# API status indicator
sys_status = get_system_status()
api_ok = bool(sys_status.get("status") == "ok")

if api_ok:
    google_configured = sys_status.get("google_api_key_configured", False)
    groq_configured = sys_status.get("groq_api_key_configured", False)
    status_msg = "✅ **Backend connected**"
    if google_configured:
        status_msg += " · 🔵 Gemini Embeddings & LLM Active"
    elif groq_configured:
        status_msg += " · 🟠 Groq LLM Active (Note: Google key needed for embeddings)"
    else:
        status_msg += " · ⚠️ **No API keys configured**. Set `GOOGLE_API_KEY` in `.env` or open Web UI at `http://localhost:8000`"
    st.info(status_msg)
else:
    st.error("❌ Cannot reach backend. Start the server: `uvicorn backend.main:app --reload --port 8000`")

st.markdown("---")

# ── Two-column layout ─────────────────────────────────────────────────────────
left_col, right_col = st.columns([3, 7], gap="large")

# ─────────────────────────────────────────────────────────────────────────────
# LEFT PANEL — Upload + File list
# ─────────────────────────────────────────────────────────────────────────────
with left_col:
    st.markdown("### 📁 Documents")

    # Upload widget
    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="PDF files will be chunked, embedded, and indexed into the vector store.",
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        if st.button("⬆️ Index Document", use_container_width=True, type="primary"):
            with st.spinner(f"Indexing **{uploaded_file.name}**…"):
                result, error_msg = upload_pdf(uploaded_file.getvalue(), uploaded_file.name)
            if result:
                st.success(
                    f"✅ Indexed **{result['chunks_indexed']}** chunks "
                    f"from **{result['pages']}** pages."
                )
                st.session_state.indexed_files = fetch_files()
            else:
                st.error(f"❌ Upload failed: {error_msg}")

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Refresh file list
    col_ref, col_clr = st.columns(2)
    with col_ref:
        if st.button("🔄 Refresh", use_container_width=True):
            st.session_state.indexed_files = fetch_files()
    with col_clr:
        if st.button("🗑️ Clear All", use_container_width=True, help="Remove all documents from vector store"):
            clear_all_files()
            st.session_state.indexed_files = fetch_files()
            st.rerun()

    if not st.session_state.indexed_files and api_ok:
        st.session_state.indexed_files = fetch_files()

    if st.session_state.indexed_files:
        st.markdown(f"**{len(st.session_state.indexed_files)} file(s) indexed:**")
        for fname in st.session_state.indexed_files:
            col_name, col_del = st.columns([4, 1])
            with col_name:
                st.markdown(f'<div class="file-badge">📄 {fname}</div>', unsafe_allow_html=True)
            with col_del:
                if st.button("❌", key=f"del_{fname}", help=f"Delete {fname}"):
                    delete_file(fname)
                    st.session_state.indexed_files = fetch_files()
                    st.rerun()
    else:
        st.info("No documents indexed yet. Upload a PDF to get started.")

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Clear chat
    if st.button("🧹 Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# RIGHT PANEL — Chat
# ─────────────────────────────────────────────────────────────────────────────
with right_col:
    st.markdown("### 💬 Chat")

    # Render chat history
    chat_container = st.container(height=520)
    with chat_container:
        if not st.session_state.messages:
            st.markdown(
                "<div style='text-align:center; color: rgba(255,255,255,0.3); "
                "padding-top: 80px; font-size: 1.1rem;'>"
                "🤖 Ask a question about your uploaded documents</div>",
                unsafe_allow_html=True,
            )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

                # Show provider badge + citations for assistant messages
                if msg["role"] == "assistant":
                    provider = msg.get("llm_provider", "")
                    if provider == "gemini":
                        badge = "🔵 **Gemini 1.5 Flash**"
                    elif provider == "groq":
                        badge = "🟠 **Groq — Llama 3.1 8B** *(fallback)*"
                    else:
                        badge = ""
                    if badge:
                        st.markdown(
                            f"<span style='font-size:0.78rem;color:rgba(255,255,255,0.45);'>"
                            f"Answered by {badge}</span>",
                            unsafe_allow_html=True,
                        )
                    sources = msg.get("sources", [])
                    if sources:
                        citation_html = " ".join(
                            f'<span class="citation-badge">📄 {s["filename"]} · p.{s["page"]}</span>'
                            for s in sources
                        )
                        st.markdown(f"**Sources:** {citation_html}", unsafe_allow_html=True)

                        with st.expander(f"📎 View {len(sources)} source excerpt(s)"):
                            for i, src in enumerate(sources, 1):
                                score_pct = int(src.get("score", 0) * 100)
                                st.markdown(
                                    f"**Excerpt {i}** — "
                                    f"`{src['filename']}` · Page **{src['page']}** "
                                    f"<span class='score-pill'>relevance {score_pct}%</span>",
                                    unsafe_allow_html=True,
                                )
                                st.markdown(
                                    f"> {src['text'][:400]}{'…' if len(src['text']) > 400 else ''}"
                                )
                                if i < len(sources):
                                    st.markdown("---")

    # Chat input
    if question := st.chat_input(
        "Ask a question about your documents…",
        disabled=not api_ok,
    ):
        # Append user message
        st.session_state.messages.append({"role": "user", "content": question, "sources": []})

        with st.spinner("🔍 Retrieving and synthesizing answer…"):
            result, err = ask_question(question)

        if result:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result.get("sources", []),
                    "llm_provider": result.get("llm_provider", ""),
                }
            )
        else:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"⚠️ Query failed: {err or 'Unknown error. Please check your API keys in Settings or .env.'}",
                    "sources": [],
                }
            )

        st.rerun()

