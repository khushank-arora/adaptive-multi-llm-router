# Adaptive Multi-LLM Evaluation & Intelligent Response Generation System

A FastAPI backend and live visual dashboard that queries multiple free-tier LLM providers concurrently, routes prompts adaptively using NLP embeddings, grounds responses with local RAG (ChromaDB), caches results in Redis (with in-memory fallback), and evaluates outputs across heuristic and semantic consensus metrics.

## Features
- **3 Free-Tier LLM Providers**: Google Gemini (`google-genai` with automatic 503/429 fallback), Groq, and OpenRouter (native `httpx`).
- **Real-Time SSE Streaming**: Non-blocking 3-column live UI (`static/index.html`) with per-model timers and status updates.
- **NLP Query Analyzer & Adaptive Routing**: Uses `all-MiniLM-L6-v2` to classify intent (`coding`, `reasoning`, `factual`, `general`) and complexity, routing simple factual queries to `fast_single` mode and complex ones to `multi_llm_eval`.
- **Semantic & Consensus Evaluation**: Scores Relevance (cosine similarity), Accuracy/Confidence, Completeness, and Clarity, plus cross-model consensus and outlier detection.
- **RAG Knowledge Grounding**: Upload `.txt`, `.md`, or `.pdf` files via `POST /api/v1/documents` to chunk, embed, and store in ChromaDB (`./chroma_db`).
- **Redis Caching**: Caches evaluation results with automatic in-memory LRU fallback if Redis is unavailable.
- **SQLite Persistence**: Async SQLAlchemy (`aiosqlite`) audit trail of queries, candidate responses, and scores.

## Quick Start

1. **Create & activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Add your GEMINI_API_KEY, GROQ_API_KEY, and OPENROUTER_API_KEY in .env
   ```

4. **Run the server**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   - Visual Dashboard: `http://localhost:8000/`
   - Swagger API Docs: `http://localhost:8000/docs`

5. **Run tests**
   ```bash
   python tests/test_pipeline.py
   ```

See [PROJECT_STATE.md](PROJECT_STATE.md) for full architecture, database schema, and SSE event details.
