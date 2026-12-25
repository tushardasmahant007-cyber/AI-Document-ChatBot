# RAG Document Chatbot (DocuMind RAG)

A fully functional, production-ready RAG (Retrieval-Augmented Generation) document intelligence platform that lets you upload PDFs, ask questions, and get **grounded answers with page-level citations** — powered by Google Gemini, LangGraph, and Qdrant.

---

## Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI + Uvicorn |
| RAG Agent | LangGraph + LangChain |
| Primary LLM | Google Gemini 1.5 Flash |
| Fallback LLM | Groq Llama 3.1 8B Instant (zero downtime) |
| Embeddings | Google `text-embedding-004` (768 dim) |
| Vector DB | Qdrant (in-memory or persistent) |
| PDF Parser | PyMuPDF |
| Web Frontend | Modern Glassmorphic Single Page App (HTML5 / Vanilla CSS / JavaScript) |
| Alternative UI | Streamlit |

---

## Quick Start

### 1. Prerequisites

- Python 3.11+
- A Google API key with Gemini access ([Get one free at Google AI Studio](https://aistudio.google.com/app/apikey))
- *(Optional)* A Groq API key for zero-downtime fallback ([Get one free at Groq Console](https://console.groq.com/keys))

### 2. Setup

```bash
# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate   # Windows
# source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Configure environment (or use Settings in the Web UI)
copy .env.example .env
# Edit .env and set: GOOGLE_API_KEY=your_key_here
```

### 3. Run

#### Option A: Modern Web UI (Recommended)
Start the application with one command — it automatically checks port availability and serves the complete Web UI at the root URL:
```bash
python run.py
# Or run with uvicorn:
# uvicorn backend.main:app --reload --port 8000
```
Open your browser at **http://localhost:8000**

#### Option B: Streamlit UI
If you prefer Streamlit, run the frontend app in a second terminal:
```bash
streamlit run frontend/app.py
```
Open your browser at **http://localhost:8501**

---

## 4. Verification

Run the end-to-end test suite:
```bash
python verify_rag.py
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web application single-page interface |
| GET | `/health` | Liveness check |
| GET | `/api/status` | System configuration, keys status, and document statistics |
| POST | `/api/config/keys` | Runtime API key configuration and testing |
| GET | `/files` | List indexed filenames |
| POST | `/upload` | Upload & index a PDF |
| DELETE | `/files/{filename}` | Delete a specific document from vector store |
| DELETE | `/files` | Clear all indexed documents from vector store |
| POST | `/chat` | Ask a question, get grounded answer + page citations |

Interactive OpenAPI documentation: **http://localhost:8000/docs**

---

## Project Structure

```
├── backend/
│   ├── config.py       # Settings, constants, and dynamic key management
│   ├── ingestion.py    # PDF → chunks → Qdrant vector upsert & delete
│   ├── rag_agent.py    # LangGraph RAG workflow & citation retrieval
│   └── main.py         # FastAPI endpoints and static file serving
├── frontend/
│   ├── index.html      # Modern Single Page Application
│   ├── style.css       # Glassmorphic dark design system
│   ├── app.js          # Interactive client logic, chat & drag-and-drop
│   └── app.py          # Streamlit UI alternative
├── verify_rag.py       # End-to-end verification script
├── requirements.txt    # Project dependencies
├── .env.example        # Environment variable template
└── README.md
```

---

## Notes & Guardrails

- **In-memory Qdrant**: By default documents live in memory. To persist between server restarts, set `QDRANT_PATH = "./qdrant_data"` in `backend/config.py`.
- **Grounded Guardrail**: If an answer cannot be verified from uploaded documents, the model responds: *"The provided documents do not contain this information."*
- **Page Citations**: Every claim is linked back to the exact PDF document and page number.
