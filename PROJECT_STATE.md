# Project State: Adaptive Multi-LLM Evaluation & Intelligent Response Generation System

## 1. System Overview & Architecture (Phase 3 — MVP 0.5.0)

The system dynamically queries 3 real, 100% free-tier LLM providers concurrently, checks a Redis/in-memory cache before making any LLM call, retrieves relevant context from a ChromaDB vector store (RAG), augments the prompt, streams responses in real-time via SSE, evaluates with semantic consensus scoring, selects the optimal response, and persists full audit logs in SQLite.

### Architectural Pipeline Flow (Phase 3)
```
User / Client Request
        │
        ├────────────────────────────────────────────────────┐
        ▼                                                    ▼
[Frontend Dashboard: GET /]                      [API Routes: app/api/routes.py]
  • Single-page visual UI (static/index.html)      • POST /api/v1/query/stream (SSE streaming)
  • Phase 3 UI:                                    • POST /api/v1/query        (Sync evaluation)
    - Knowledge Base Upload panel (drag & drop)    • GET  /api/v1/history      (Audit trail)
    - Cache Hit banner (⚡ Instant Response)        • GET  /api/v1/health       (Providers+Cache+RAG)
    - RAG Retrieved banner with source preview     • POST /api/v1/documents    (Document upload)
    - NLP Routing banner                           • GET  /api/v1/documents    (List knowledge base)
    - Skipped columns / consensus badges           • DELETE /api/v1/documents/{doc_id}
    - 3-column live model grid                     • DELETE /api/v1/cache      (Clear cache)
    - Winner card with RAG augmented badge         • GET  /                    (Dashboard)
    - Collapsible history
        │
        ▼
[Cache Service: app/services/cache_service.py]     ← NEW (Phase 3)
  • Redis asyncio client (graceful fallback to in-memory LRU dict)
  • Exact cache key: SHA-256(lowercase normalised prompt)
  • TTL: REDIS_CACHE_TTL_SECONDS (default 3600s)
  • On HIT → emit {"event": "cache_hit", ...} and return instantly
  • On MISS → continue pipeline
        │
        ▼
[Query Analyzer: app/services/query_analyzer.py]   (Phase 2)
  • all-MiniLM-L6-v2 singleton
  • Intent: coding | reasoning | factual | general
  • Complexity: low | medium | high
  • Routing: fast_single → Groq only | multi_llm_eval → all 3 providers
  • Emits: {"event": "query_analyzed", ...}
        │
        ▼
[RAG Service: app/services/rag_service.py]         ← NEW (Phase 3)
  • ChromaDB PersistentClient at ./chroma_db
  • Reuses all-MiniLM-L6-v2 embeddings (shared singleton)
  • RecursiveCharacterTextSplitter (512 tokens, 64 overlap)
  • Retrieves top-k chunks with cosine similarity > RAG_SIMILARITY_THRESHOLD (0.35)
  • Augments prompt: prepends retrieved context blocks
  • Emits: {"event": "rag_retrieved", "sources": [...]}
  • Documents: ingest_document, list_documents, delete_document, stats
        │
        ▼
[Controller Layer: app/controllers/query_controller.py]
  • execute_query_stream() (SSE):
      1. cache check → cache_hit SSE (early return)
      2. query_analyzed SSE
      3. RAG retrieval → rag_retrieved SSE
      4. Prompt augmentation (if RAG chunks found)
      5. Fan-out asyncio.Queue workers per active provider
      6. model_status / model_done SSE events
      7. evaluate_and_rank_async (Phase 2 semantic evaluator)
      8. evaluation_done SSE with rag_sources, rag_augmented flag
      9. SQLite persistence + cache write (non-blocking asyncio.create_task)
  • execute_query() (sync): same pipeline, no SSE
        │
        ├────────────────────────────────────────────────────┐
        ▼                                                    ▼
[LLM Services: app/services/llm_service.py]      [Evaluator: app/services/evaluator_service.py]
  • Gemini (google-genai, fallback chain)           • evaluate_and_rank_async (semantic)
  • Groq (httpx native, model fallback)             • evaluate_and_rank (legacy sync)
  • OpenRouter (httpx native)                       • 4-metric heuristic + consensus scoring
        │                                                    │
        └────────────────────────┬───────────────────────────┘
                                 │
                                 ▼
              [Storage Layer]
               SQLite (aiosqlite) ← app/models/database.py
               ChromaDB (./chroma_db) ← app/services/rag_service.py
               Redis / In-Memory Cache ← app/services/cache_service.py
```

---

## 2. Current Scope (Phase 3 — MVP 0.5.0 — COMPLETE ✅)

### Phase 1 (MVP 0.1–0.3) & Phase 2 (MVP 0.4.0) — see history below
All Phase 1 and Phase 2 features remain fully intact and backward-compatible.

### Phase 3 New Features

#### 3.1 Redis Semantic Cache (`app/services/cache_service.py`)
- **Backend**: `redis.asyncio` with auto-connection on first use; falls back to in-process LRU dict (256 entries) if Redis is unavailable — **app never fails without Redis**.
- **Cache key**: `SHA-256(lowercase normalised prompt)` with prefix `llm_eval:`.
- **TTL**: `REDIS_CACHE_TTL_SECONDS` (default 3600s).
- **Cache hit**: controller emits `{"event": "cache_hit", ...}` SSE immediately with cached `final_response`, `candidates`, `rag_sources`, `query_analysis` — zero LLM API calls.
- **Cache write**: after each fresh evaluation, `CacheService.set()` is called as a non-blocking `asyncio.create_task`.
- **API**: `DELETE /api/v1/cache` clears all cached entries; `GET /api/v1/health` reports backend, entry count, and Redis version.

#### 3.2 RAG Knowledge Grounding (`app/services/rag_service.py`)
- **Vector store**: ChromaDB `PersistentClient` at `./chroma_db`, cosine distance space, collection `knowledge_base`.
- **Embeddings**: reuses `all-MiniLM-L6-v2` singleton from `query_analyzer._get_model()` — no duplicate model load.
- **Chunking**: `langchain_text_splitters.RecursiveCharacterTextSplitter` (512 chars, 64 overlap).
- **Formats**: `.txt`, `.md`, `.pdf` (via `pypdf`), max 10 MB.
- **Similarity threshold**: `RAG_SIMILARITY_THRESHOLD = 0.35` (cosine similarity from ChromaDB distance).
- **Augmentation**: `build_augmented_prompt()` prepends retrieved chunks with source labels to the user prompt before sending to LLMs.
- **SSE event**: `{"event": "rag_retrieved", "sources_count": N, "sources": [{filename, similarity, text_preview, doc_id}, ...]}`.
- **APIs**: `POST /api/v1/documents` (upload), `GET /api/v1/documents` (list), `DELETE /api/v1/documents/{doc_id}` (delete).

#### 3.3 Updated Routes (`app/api/routes.py`)
- `POST /api/v1/documents` — UploadFile, validates ext (.txt/.md/.pdf) and size (≤10MB), calls `RAGService.ingest_document`.
- `GET /api/v1/documents` — returns `DocumentListResponse` with all ingested docs.
- `DELETE /api/v1/documents/{doc_id}` — removes all chunks for doc_id from ChromaDB.
- `DELETE /api/v1/cache` — clears Redis or in-memory cache.
- `GET /api/v1/health` — now includes `cache` and `rag` stats blocks.

#### 3.4 Updated Schemas (`app/schemas/query_schema.py`)
- `RAGSource` — chunk retrieved from ChromaDB (chunk_id, doc_id, filename, text, similarity, chunk_index).
- `DocumentUploadResponse` — response from `/documents` POST.
- `DocumentListResponse` — response from `/documents` GET.
- `QueryResponse.rag_sources` — `Optional[List[RAGSource]]` added.
- `QueryResponse.cache_hit` — `bool` flag.
- `HistoryItem.rag_sources` — `Optional[List[RAGSource]]` added.

#### 3.5 Phase 3 Dashboard UI (`static/index.html`)
- **Knowledge Base Upload Panel** — drag-and-drop or click-to-upload, shows doc list with chunk counts, delete buttons, Clear Cache button.
- **Cache Hit Banner** — `⚡ Cache Hit — Instant Response` with provider/model shown; populates winner card and model cards from cache.
- **RAG Retrieved Banner** — shows each retrieved chunk's filename, similarity %, and text preview.
- **RAG Augmented Badge** — shown on winner card when response used RAG context.
- **Model status** shows `[RAG augmented]` label in generating message.

---

## 3. Database Schema Overview

### `queries` table
| Column | Type | Notes |
|--------|------|-------|
| `id` | String(36) PK | UUID |
| `prompt` | Text | Original user prompt (not augmented) |
| `winning_provider` | String(50) | |
| `winning_model` | String(50) | |
| `selection_reason` | Text | |
| `best_response` | Text | |
| `created_at` | DateTime | UTC |
| `query_intent` | String(50) **nullable** | Phase 2 |
| `query_complexity` | String(20) **nullable** | Phase 2 |
| `routing_mode` | String(30) **nullable** | Phase 2 |
| `routing_reason` | Text **nullable** | Phase 2 |

### `model_responses` table
| Column | Type | Notes |
|--------|------|-------|
| `id` | String(36) PK | |
| `query_id` | FK → queries.id | Indexed |
| `provider_name` | String(50) | |
| `model_name` | String(50) | |
| `response_text` | Text | |
| `latency_ms` | Float | |
| `is_winner` | Boolean | |
| `created_at` | DateTime | UTC |

### `evaluation_scores` table
| Column | Type | Notes |
|--------|------|-------|
| `id` | String(36) PK | |
| `query_id` | FK → queries.id | Indexed |
| `provider_name` | String(50) | |
| `model_name` | String(50) | |
| `relevance_score` | Float | Phase 2: semantic cosine sim |
| `accuracy_confidence_score` | Float | |
| `completeness_score` | Float | |
| `clarity_score` | Float | |
| `total_score` | Float | |
| `score_breakdown` | JSON | Diagnostics & sub-metrics |
| `created_at` | DateTime | UTC |
| `consensus_score` | Float **nullable** | Phase 2 |
| `verification_flag` | String(20) **nullable** | Phase 2: "OUTLIER" |

> [!IMPORTANT]
> `init_db()` applies idempotent `ALTER TABLE ... ADD COLUMN` for all Phase 2 columns after `create_all`. Existing databases from Phase 1 are automatically migrated on startup — no manual deletion required.

### ChromaDB (Phase 3 — `./chroma_db`)
Collection `knowledge_base`, cosine distance space.
Chunk metadata stored per document:
- `doc_id` (UUID), `filename`, `chunk_index`, `total_chunks`, `mime_type`

---

## 4. Roadmap

### Phase 1 (MVP 0.1–0.3) ✅ COMPLETE
- [x] 3 real free LLM providers (Gemini, Groq, OpenRouter)
- [x] Automatic Gemini 503/429 fallback chain
- [x] SSE streaming pipeline with asyncio fan-out
- [x] Live 3-column visual dashboard
- [x] 4-metric heuristic evaluator
- [x] SQLite persistence with SQLAlchemy async ORM

### Phase 2 (MVP 0.4.0) ✅ COMPLETE
- [x] NLP QueryAnalyzer — intent, complexity, routing (MiniLM embeddings)
- [x] Adaptive routing — `fast_single` vs `multi_llm_eval`
- [x] Semantic relevance + cross-model consensus scoring
- [x] OUTLIER flagging (`verification_flag`)
- [x] SSE `query_analyzed` and `model_skipped` events
- [x] Phase 2 DB columns + auto-migration in `init_db()`
- [x] Phase 2 routing banner + consensus badges in UI

### Phase 3 (MVP 0.5.0) ✅ COMPLETE
- [x] Redis cache with graceful in-memory fallback
- [x] `cache_hit` SSE event — instant response on cache hit
- [x] ChromaDB RAG vector store (local persistent)
- [x] Document ingestion: `.txt`, `.md`, `.pdf` via `POST /api/v1/documents`
- [x] RAG retrieval + prompt augmentation before LLM calls
- [x] `rag_retrieved` SSE event with source badges
- [x] Knowledge Base upload panel in UI (drag-and-drop)
- [x] Cache Hit banner in UI
- [x] RAG Augmented badge on winner card
- [x] `DELETE /api/v1/cache` and `DELETE /api/v1/documents/{doc_id}` endpoints
- [x] Health endpoint reports cache + RAG stats

### Phase 4: Enterprise Scale (Future)
- [ ] **Kafka KRaft**: Async LLM dispatch and evaluation pipelines
- [ ] **PostgreSQL + asyncpg**: Migrate from SQLite
- [ ] **LLM-as-a-Judge**: Secondary meta-evaluation alongside heuristics
- [ ] **Scikit-learn Router**: Predictive classifier for pre-execution provider selection
- [ ] **Dynamic weight tuning**: Adjust metric weights per intent type
- [ ] **Automated regression benchmarks**: Evaluation against fixed datasets

---

## 5. Folder & File Map
```
llm_adapter/
├── PROJECT_STATE.md             # Living architecture specification
├── requirements.txt             # All dependencies incl. Phase 3 (redis, chromadb, langchain-text-splitters, pypdf)
├── .env.example                 # Environment variable templates
├── .env                         # Active environment (DO NOT COMMIT, DO NOT MODIFY)
├── mvp_data.db                  # SQLite auto-generated at startup
├── chroma_db/                   # ChromaDB persistent vector store (Phase 3, auto-created)
├── static/
│   └── index.html               # Phase 3 UI: KB upload panel, cache hit/RAG banners, 3-column grid
├── tests/
│   └── test_pipeline.py         # Phase 2 integration tests (Phase 3 tests to be added)
└── app/
    ├── __init__.py
    ├── main.py                  # FastAPI init, lifespan, static mount, router
    ├── core/
    │   ├── __init__.py
    │   └── config.py            # Settings: REDIS_URL, REDIS_CACHE_TTL_SECONDS, CHROMA_DB_PATH,
    │                            #           RAG_TOP_K, RAG_SIMILARITY_THRESHOLD, all API keys
    ├── api/
    │   ├── __init__.py
    │   └── routes.py            # Routes: /query, /query/stream, /history, /health,
    │                            #         /documents (POST/GET/DELETE), /cache (DELETE)
    ├── controllers/
    │   ├── __init__.py
    │   └── query_controller.py  # Phase 3: Cache → RAG → Analyzer → LLM fan-out → Eval → DB → Cache write
    ├── services/
    │   ├── __init__.py
    │   ├── llm_service.py       # Gemini (fallback chain), Groq, OpenRouter (httpx native)
    │   ├── query_analyzer.py    # Phase 2: MiniLM intent/complexity/routing
    │   ├── evaluator_service.py # Phase 2: semantic + consensus + legacy heuristic
    │   ├── cache_service.py     # Phase 3: Redis asyncio + in-memory LRU fallback
    │   └── rag_service.py       # Phase 3: ChromaDB + MiniLM + RecursiveTextSplitter + pypdf
    ├── models/
    │   ├── __init__.py
    │   └── database.py          # SQLAlchemy async ORM + idempotent Phase 2 ALTER TABLE migration
    └── schemas/
        ├── __init__.py
        └── query_schema.py      # Pydantic schemas incl. RAGSource, DocumentUploadResponse (Phase 3)
```

---

## 6. How to Run & Verify

### Environment Variables (`.env`)
```
GEMINI_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key
OPENROUTER_API_KEY=your_openrouter_key
DATABASE_URL=sqlite+aiosqlite:///./mvp_data.db
# Phase 3 (optional — defaults shown)
REDIS_URL=redis://localhost:6379/0
REDIS_CACHE_TTL_SECONDS=3600
RAG_TOP_K=3
RAG_SIMILARITY_THRESHOLD=0.35
```

> [!NOTE]
> Redis is **optional**. If not running, the app automatically falls back to an in-process LRU cache (256 entries). Start Redis with `docker run -d -p 6379:6379 redis:7-alpine` or `redis-server` if installed.

### Starting the Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Using the Knowledge Base
1. Open `http://localhost:8000/`
2. Expand the **📚 Knowledge Base** panel
3. Drag-and-drop or click to upload `.txt`, `.md`, or `.pdf` files
4. Submit a query — RAG context will appear in the **RAG Retrieved** banner

### Testing Cache
1. Submit any query and wait for `evaluation_done`
2. Submit the **exact same prompt** again → instant `⚡ Cache Hit` response

### Running the Test Suite
```bash
python tests/test_pipeline.py
```

---

## 7. SSE Event Reference (Phase 3)

| Event | Trigger | Key Fields |
|-------|---------|-----------|
| `cache_hit` | Cache hit on prompt | `final_response`, `winning_provider`, `rag_sources`, `candidates` |
| `query_analyzed` | After NLP analysis | `intent`, `complexity`, `routing_mode`, `recommended_models` |
| `rag_retrieved` | RAG chunks found | `sources_count`, `sources[].filename`, `sources[].similarity`, `sources[].text_preview` |
| `model_status` | Provider starts/retries | `provider`, `status` (generating/retrying), `message` |
| `model_skipped` | fast_single bypass | `provider`, `model`, `message` |
| `model_done` | Provider completes | `provider`, `model`, `response`, `latency_ms`, `success`, `error` |
| `evaluation_done` | All done | `winner`, `final_response`, `evaluations`, `query_analysis`, `rag_sources`, `rag_augmented` |

---

## 8. Strict Governance Rule
> **Rule**: Any modification to directory structures, database schemas, API contracts, provider interfaces, or roadmap phases must be immediately updated in this `PROJECT_STATE.md` file so subsequent agent sessions or engineers have complete, accurate context without needing to rescan the repository.
