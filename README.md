# Adaptive Multi-LLM Evaluation & Intelligent Response Generation System

A lightweight, self-contained FastAPI backend and visual evaluation dashboard that concurrently queries three free-tier LLM providers (**Google Gemini**, **Groq**, and **OpenRouter**), routes prompts adaptively via NLP + Scikit-learn, scores candidate responses with semantic embeddings and cross-model consensus, and persists full evaluation telemetry and user feedback in SQLite — running locally with a single `uvicorn` command.

---

## Architecture Flow Diagram

```text
User / Client Request
        │
        ├──────────────────────────────────────────────────────┐
        ▼                                                      ▼
[Visual Dashboard: GET /]                        [FastAPI Routes: app/api/routes.py]
  • Light UI with sample prompt suggestions        • POST /api/v1/query/stream         (SSE streaming)
  • Model Performance Leaderboard Bar              • POST /api/v1/query                (Sync evaluation)
  • Retrain ML Router button                       • POST /api/v1/queries/{id}/feedback (👍 / 👎 rating)
  • NLP / ML Routing Analysis Banner               • GET  /api/v1/analytics            (Leaderboard)
  • Live 3-Column SSE Comparison Grid              • POST /api/v1/router/train         (Train ML router)
  • Winning Answer Card + 👍/👎 Feedback           • GET  /api/v1/history              (Audit trail)
  • Collapsible Recent Query History               • GET  /api/v1/health               (Health & ML status)
        │
        ▼
[NLP Query Analyzer & Adaptive ML Router]
  • app/services/query_analyzer.py + app/services/ml_router.py
  • Shared `all-MiniLM-L6-v2` (sentence-transformers, CPU) singleton
  • Intent detection (`coding | reasoning | factual | general`) & complexity scoring (`low | medium | high`)
  • Routing:
      - `multi_llm_eval` → Concurrent fan-out to Gemini, Groq, and OpenRouter
      - `fast_single`    → Single provider: uses Scikit-learn `LogisticRegression` prediction when trained
                           (>= 10 historical queries), otherwise defaults to lowest-latency provider (Groq)
        │
        ▼
[Controller Layer: app/controllers/query_controller.py]
  • Concurrent `asyncio.Queue` SSE fan-out (`query_analyzed`, `model_skipped`, `model_status`, `model_done`, `evaluation_done`)
        │
        ├──────────────────────────────────────────────────────┐
        ▼                                                      ▼
[LLM Providers: app/services/llm_service.py]     [Semantic Consensus Evaluator: evaluator_service.py]
  • Gemini (`google-genai` w/ 503/429 fallback)    • Semantic Relevance (`all-MiniLM-L6-v2` cosine similarity)
  • Groq (native `httpx` REST client)              • Accuracy/Confidence, Completeness, Clarity (0–10 scale)
  • OpenRouter (native `httpx` REST client)        • Pairwise Cross-Model Consensus + OUTLIER detection
        │                                                      │
        └──────────────────────────┬───────────────────────────┘
                                   ▼
                 [Storage Layer: SQLite + Joblib]
                   • `mvp_data.db` via SQLAlchemy async (`aiosqlite`)
                   • `models/router_model.joblib` (trained Scikit-learn router)
```

---

## Local Setup Instructions

1. **Create & activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and add your free-tier API keys:
   - `GEMINI_API_KEY` — Google AI Studio
   - `GROQ_API_KEY` — Groq Console
   - `OPENROUTER_API_KEY` — OpenRouter Keys

4. **Start the application**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   - **Visual Dashboard:** `http://localhost:8000/`
   - **Interactive Swagger Docs:** `http://localhost:8000/docs`

5. **Run automated tests**
   ```bash
   pytest tests/test_core.py -v
   ```
   *(Optionally run `python tests/test_pipeline.py` to exercise live provider API calls against `.env` keys.)*

---

## Key API Endpoints Summary

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serves the single-page light visual evaluation dashboard (`static/index.html`) |
| `POST` | `/api/v1/query/stream` | Streams `query_analyzed`, `model_skipped`, `model_status`, `model_done`, and `evaluation_done` events over SSE |
| `POST` | `/api/v1/query` | Synchronous multi-LLM evaluation returning candidate scores, selection reason, and winner |
| `POST` | `/api/v1/queries/{query_id}/feedback` | Submits user rating (`{"rating": 1}` Helpful or `{"rating": -1}` Not Helpful) |
| `GET` | `/api/v1/analytics` | Returns Model Performance Leaderboard (wins, win rate %, avg score, avg latency, positive votes) & ML router state |
| `POST` | `/api/v1/router/train` | Trains the Scikit-learn `LogisticRegression` router on SQLite history (`>= 10` queries) and saves `models/router_model.joblib` |
| `GET` | `/api/v1/history` | Fetches paginated query history, candidate responses, routing metadata, and user ratings |
| `GET` | `/api/v1/health` | Reports API health, provider key availability, SQLite status, and ML router readiness |

For full database schema and internal design notes, see [`PROJECT_STATE.md`](PROJECT_STATE.md).
