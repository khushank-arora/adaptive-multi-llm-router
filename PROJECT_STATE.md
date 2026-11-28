# Project State: Adaptive Multi-LLM Evaluation & Intelligent Response Generation System

## 1. System Overview & Architecture (Demo-Ready — v1.0.0)

The **Adaptive Multi-LLM Evaluation and Intelligent Response Generation System** is a lightweight, self-contained FastAPI backend and visual evaluation dashboard that runs locally with a single `uvicorn` command (no Docker, Kafka, Redis, or ChromaDB required). **Status: Demo-Ready.**

### Architectural Pipeline Flow
```
User / Client Request
        │
        ├────────────────────────────────────────────────────┐
        ▼                                                    ▼
[Frontend Dashboard: GET /]                      [API Routes: app/api/routes.py]
  • Light Tailwind UI (static/index.html)          • POST /api/v1/query/stream         (SSE streaming)
  • Sample Prompt Suggestion Chips                 • POST /api/v1/query                (Sync evaluation)
  • Model Performance Leaderboard Bar              • POST /api/v1/queries/{id}/feedback (👍/👎 rating)
  • Retrain ML Router button                       • GET  /api/v1/analytics            (Leaderboard)
  • NLP/ML Routing Banner                          • POST /api/v1/router/train         (Train ML router)
  • Non-blocking 3-column live grid                • GET  /api/v1/history              (Audit trail)
  • Winner card + 👍/👎 Feedback buttons           • GET  /api/v1/health               (Health & ML status)
  • Collapsible Query History                      • GET  /                            (Dashboard)
        │
        ▼
[Query Analyzer & ML Router]
  • app/services/query_analyzer.py + app/services/ml_router.py
  • all-MiniLM-L6-v2 singleton (CPU)
  • Intent Detection: coding | reasoning | factual | general
  • Complexity Scoring: low | medium | high (structural + semantic anchors)
  • Routing Decision (Problem difficulty & intent take precedence over prompt length):
      a) Historical Semantic Match: If prompt cosine similarity >= 0.88 vs past SQLite evaluated query
         with clear winner or user_rating == 1 -> routing_mode = 'adaptive_single' (routes directly)
      b) Moderate / Difficult Queries Checked FIRST ('multi_llm_eval'): Algorithmic/coding/reasoning
         triggers ("solve", "leetcode", "backtracking", "dp", "design", "compare", etc.) OR MiniLM
         similarity closer to complex/coding anchors than simple factual anchors -> complexity = 'medium'/'high',
         routing_mode = 'multi_llm_eval' (all 3 models), regardless of prompt length.
      c) Easy Factual / General Fast-Path ('fast_single'): Only when zero coding/reasoning signals exist
         AND embedding aligns closer to simple factual/definitional anchors -> complexity = 'low',
         routing_mode = 'fast_single'. Selects MLRouter prediction (if trained) else Groq else Gemini.
  • Emits SSE: {"event": "query_analyzed", ...}
        │
        ▼
[Controller Layer: app/controllers/query_controller.py]
  • Concurrent fan-out via asyncio.Queue + asyncio.create_task
  • Yields model_skipped for bypassed providers in fast_single mode
  • Yields model_status (generating / retrying fallback) & model_done per provider
        │
        ├────────────────────────────────────────────────────┐
        ▼                                                    ▼
[LLM Services: app/services/llm_service.py]      [Evaluator: app/services/evaluator_service.py]
  • Gemini (google-genai, 503/429 fallback chain)   • evaluate_and_rank_async (semantic + consensus)
  • Groq (native httpx REST)                        • evaluate_and_rank (legacy sync)
  • OpenRouter (native httpx REST)                  • 4 metrics: Relevance, Accuracy, Completeness, Clarity
        │                                           • Cross-model pairwise cosine consensus + OUTLIER flag
        └────────────────────────┬───────────────────────────┘
                                 │
                                 ▼
              [Single Storage Layer: SQLite + Joblib]
               • SQLite via aiosqlite (mvp_data.db) ← app/models/database.py
               • Trained Scikit-learn model (models/router_model.joblib)
```

---

## 2. Active Stack & Core Capabilities

- **Backend**: FastAPI + Uvicorn + Pydantic v2 + SQLAlchemy Async (`aiosqlite`)
- **LLM Providers (Zero-Mock, Free Tier)**:
  - Google Gemini (`google-genai` SDK with fallback chain: `gemini-3.5-flash-lite → gemini-3.8-flash → gemini-3.6-flash`)
  - Groq (`httpx` native REST client)
  - OpenRouter (`httpx` native REST client)
- **NLP & Semantic Evaluation (`sentence-transformers`)**:
  - Shared `all-MiniLM-L6-v2` singleton for prompt intent/complexity analysis, semantic relevance, and cross-model consensus evaluation.
- **Scikit-learn Adaptive ML Router (`app/services/ml_router.py`) & Semantic Match (`query_analyzer.py`)**:
  - `LogisticRegression` (with `StandardScaler`) trained on 384-dim `all-MiniLM-L6-v2` embeddings + 6 prompt length/complexity numeric features.
  - Trains on historical SQLite `queries` records with sample weights (`2.5x` for `user_rating == 1`, `0.5x` for `user_rating == -1`, `1.0x` unrated); saved to `models/router_model.joblib` (`>= 10` samples required).
  - **Adaptive Single-Model Routing (`adaptive_single`)**:
    1. **Historical Semantic Match**: Checks incoming prompt against historical SQLite queries (`cosine_similarity >= 0.88`, excluding disliked `user_rating == -1`). Matches route directly to the historical winner with reason `"Matched prior high-accuracy evaluation (similarity X%) — routed directly to <Model>"`.
    2. **ML Confidence Threshold**: For `low`/`medium` complexity novel prompts, routes directly to the Scikit-learn predicted provider when prediction confidence `>= 0.65`.
    3. Otherwise fans out to all 3 providers (`multi_llm_eval`).
  - UI highlights the selected model (`⚡ Selected Optimal Model`) and explicitly marks skipped columns (`⏭️ Skipped — <Model> selected as more accurate for this query type`).
- **User Feedback & Live Leaderboard**:
  - `POST /api/v1/queries/{query_id}/feedback` stores `user_rating` (`1` Helpful / `-1` Not Helpful).
  - `GET /api/v1/analytics` aggregates per-model wins, win rate %, average evaluation score, average latency (ms), and positive feedback count.

---

## 3. Database Schema (`mvp_data.db`)

### `queries`
| Column | Type | Notes |
|--------|------|-------|
| `id` | String(36) PK | UUID |
| `prompt` | Text | User prompt |
| `winning_provider` | String(50) | |
| `winning_model` | String(50) | |
| `selection_reason` | Text | |
| `best_response` | Text | |
| `created_at` | DateTime | UTC |
| `query_intent` | String(20) nullable | `coding \| reasoning \| factual \| general` |
| `query_complexity` | String(10) nullable | `low \| medium \| high` |
| `routing_mode` | String(20) nullable | `fast_single \| multi_llm_eval` |
| `routing_reason` | Text nullable | |
| `user_rating` | Integer nullable | `1` (Helpful), `-1` (Not Helpful), or `NULL` |

### `model_responses` & `evaluation_scores`
- `model_responses`: `id`, `query_id` (FK), `provider_name`, `model_name`, `response_text`, `latency_ms`, `is_winner`, `created_at`.
- `evaluation_scores`: `id`, `query_id` (FK), `provider_name`, `model_name`, `relevance_score`, `accuracy_confidence_score`, `completeness_score`, `clarity_score`, `total_score`, `score_breakdown` (JSON), `consensus_score`, `verification_flag`, `created_at`.
- `init_db()` runs idempotent `ALTER TABLE` migrations automatically on startup for any missing columns.

---

## 4. Folder & File Map
```
llm_adapter/
├── PROJECT_STATE.md             # Living architecture, schema & stack spec
├── README.md                    # Setup & quick-start guide
├── HOW_IT_WORKS.md              # Detailed system walkthrough
├── requirements.txt             # Lightweight deps (FastAPI, SQLAlchemy, sentence-transformers, scikit-learn, joblib)
├── .env.example                 # API key template
├── .env                         # Active environment keys (DO NOT COMMIT)
├── .gitignore                   # Git exclusions
├── mvp_data.db                  # SQLite database (auto-generated at runtime)
├── models/
│   └── router_model.joblib      # Saved Scikit-learn router (created on /router/train)
├── static/
│   └── index.html               # Single-page light Tailwind SSE dashboard, sample prompts, leaderboard & feedback UI
├── tests/
│   ├── test_core.py             # Lightweight pytest suite (QueryAnalyzer, EvaluatorService, /analytics)
│   └── test_pipeline.py         # Full live API integration tests
└── app/
    ├── __init__.py
    ├── main.py                  # FastAPI initialization, lifespan/DB init, router registration
    ├── core/
    │   ├── __init__.py
    │   └── config.py            # Pydantic BaseSettings
    ├── api/
    │   ├── __init__.py
    │   └── routes.py            # /query, /query/stream, /queries/{id}/feedback, /analytics, /router/train, /history, /health
    ├── controllers/
    │   ├── __init__.py
    │   └── query_controller.py  # Pipeline orchestrator, feedback, analytics, training
    ├── services/
    │   ├── __init__.py
    │   ├── llm_service.py       # Gemini (fallback chain), Groq, OpenRouter (httpx)
    │   ├── query_analyzer.py    # NLP intent/complexity & adaptive routing integration
    │   ├── ml_router.py         # Scikit-learn LogisticRegression router (train + predict)
    │   └── evaluator_service.py # Semantic relevance + cross-model consensus + heuristics
    ├── models/
    │   ├── __init__.py
    │   └── database.py          # Async SQLAlchemy ORM + auto-migration
    └── schemas/
        ├── __init__.py
        └── query_schema.py      # Pydantic schemas incl. Feedback, Analytics, RouterTrain
```

---

## 5. How to Run (Demo-Ready)
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
- Visual Dashboard: `http://localhost:8000/`
- Swagger Docs: `http://localhost:8000/docs`
- Core Pytest Suite: `pytest tests/test_core.py -v`
- Full Live Integration Tests: `python te
sts/test_pipeline.py`

---

## 6. Strict Governance Rule
> **Rule**: Any modification to directory structures, database schemas, API contracts, provider interfaces, or roadmap phases must be immediately updated in this `PROJECT_STATE.md` file so subsequent sessions have accurate context without scanning the whole repo.
