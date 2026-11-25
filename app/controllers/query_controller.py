"""Query Controller — Phase 3: RAG Knowledge Grounding + Redis Caching.

Pipeline (SSE streaming):
  1. Check Redis/in-memory cache → emit cache_hit and return immediately on hit.
  2. NLP query analysis → emit query_analyzed.
  3. RAG retrieval from ChromaDB → emit rag_retrieved (if chunks found).
  4. Augment prompt with RAG context if chunks retrieved.
  5. Fan-out to active providers → emit model_status / model_done per provider.
  6. Semantic + consensus evaluation → emit evaluation_done.
  7. Persist to SQLite + write result to cache.
"""

import json
import uuid
import asyncio
import logging
from typing import List, Dict, Any, AsyncGenerator, Optional
from datetime import datetime, timezone
from sqlalchemy import select, func
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import HTTPException, status

from app.schemas.query_schema import (
    QueryRequest,
    QueryResponse,
    QueryAnalysisResult,
    HistoryResponse,
    HistoryItem,
    CandidateResponse,
    ScoreBreakdown,
    MetricDetail,
    RAGSource,
)
from app.services.llm_service import LLMServiceManager, BaseLLMProvider, LLMResponse
from app.services.evaluator_service import EvaluatorService
from app.services.query_analyzer import QueryAnalyzer
from app.services.cache_service import CacheService
from app.services.rag_service import RAGService, build_augmented_prompt, RAGChunk
from app.models.database import (
    QueryRecord,
    ModelResponseRecord,
    EvaluationScoreRecord,
    AsyncSessionLocal,
)
from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class QueryController:
    """Phase 3 orchestrator: Cache → RAG → QueryAnalyzer → LLM Fan-out → Semantic Eval → DB."""

    def __init__(self):
        self.llm_manager = LLMServiceManager()

    # ---------------------------------------------------------------------------
    # DB Persistence helper
    # ---------------------------------------------------------------------------

    async def _persist_query(
        self,
        db: AsyncSession,
        query_id: str,
        prompt: str,
        winning_provider: str,
        winning_model: str,
        selection_reason: str,
        best_response: str,
        candidates: List[CandidateResponse],
        created_timestamp: datetime,
        query_analysis=None,
    ) -> None:
        """Persist query, model responses, and evaluation scores to SQLite."""
        query_record = QueryRecord(
            id=query_id,
            prompt=prompt,
            winning_provider=winning_provider,
            winning_model=winning_model,
            selection_reason=selection_reason,
            best_response=best_response,
            created_at=created_timestamp,
            query_intent=query_analysis.intent if query_analysis else None,
            query_complexity=query_analysis.complexity if query_analysis else None,
            routing_mode=query_analysis.routing_mode if query_analysis else None,
            routing_reason=query_analysis.reason if query_analysis else None,
        )
        db.add(query_record)

        for candidate in candidates:
            resp_record = ModelResponseRecord(
                id=str(uuid.uuid4()),
                query_id=query_id,
                provider_name=candidate.provider_name,
                model_name=candidate.model_name,
                response_text=candidate.response_text,
                latency_ms=candidate.latency_ms,
                is_winner=candidate.is_winner,
                created_at=created_timestamp,
            )
            db.add(resp_record)

            cons_score = candidate.scores.accuracy_confidence.details.get("consensus_score")
            ver_flag = candidate.scores.accuracy_confidence.details.get("verification_flag")

            eval_record = EvaluationScoreRecord(
                id=str(uuid.uuid4()),
                query_id=query_id,
                provider_name=candidate.provider_name,
                model_name=candidate.model_name,
                relevance_score=candidate.scores.relevance.score,
                accuracy_confidence_score=candidate.scores.accuracy_confidence.score,
                completeness_score=candidate.scores.completeness.score,
                clarity_score=candidate.scores.clarity.score,
                total_score=candidate.scores.total_score,
                score_breakdown=candidate.scores.model_dump(),
                consensus_score=cons_score,
                verification_flag=ver_flag,
                created_at=created_timestamp,
            )
            db.add(eval_record)

        await db.commit()

    # ---------------------------------------------------------------------------
    # Synchronous batch endpoint (POST /api/v1/query)
    # ---------------------------------------------------------------------------

    async def execute_query(self, payload: QueryRequest, db: AsyncSession) -> QueryResponse:
        """
        Phase 3 batch flow:
          1. Cache check
          2. NLP query analysis
          3. RAG retrieval + prompt augmentation
          4. Concurrent LLM querying
          5. Async semantic evaluation + consensus
          6. DB persistence + cache write
          7. Response formatting
        """
        prompt = payload.prompt.strip()

        # ── 1. Cache check ────────────────────────────────────────────────────
        cached = await CacheService.get(prompt)
        if cached:
            logger.info(f"Sync cache HIT for prompt snippet: '{prompt[:60]}'")
            # Reconstruct a minimal QueryResponse from cached payload
            # (cache stores the full eval_payload dict from streaming)
            candidates_raw = cached.get("candidates", [])
            winner_data = cached.get("winner", {})
            return QueryResponse(
                query_id=cached.get("query_id", str(uuid.uuid4())),
                prompt=prompt,
                winning_provider=cached.get("winning_provider", ""),
                winning_model=cached.get("winning_model", ""),
                selection_reason=cached.get("selection_reason", ""),
                best_response=cached.get("final_response", ""),
                candidates=[],
                created_at=datetime.now(timezone.utc),
                cache_hit=True,
            )

        all_providers = self.llm_manager.get_all_providers()
        provider_names = [p.provider_name for p in all_providers]

        # ── 2. Analyze prompt ─────────────────────────────────────────────────
        analysis = await QueryAnalyzer.analyze(prompt, provider_names)
        logger.info(f"Query analyzed: intent={analysis.intent}, complexity={analysis.complexity}, routing={analysis.routing_mode}")

        # ── 3. RAG retrieval ──────────────────────────────────────────────────
        rag_chunks: List[RAGChunk] = []
        try:
            rag_chunks = await RAGService.retrieve(
                prompt, top_k=settings.RAG_TOP_K, threshold=settings.RAG_SIMILARITY_THRESHOLD
            )
        except Exception as e:
            logger.warning(f"RAG retrieval failed (non-fatal): {e}")

        effective_prompt = build_augmented_prompt(prompt, rag_chunks) if rag_chunks else prompt

        # ── 4. Filter providers based on routing ─────────────────────────────
        if analysis.routing_mode == "fast_single":
            active_providers = [p for p in all_providers if p.provider_name in analysis.recommended_models]
            if not active_providers:
                active_providers = all_providers[:1]
        else:
            active_providers = all_providers

        # ── 5. Query LLMs concurrently ────────────────────────────────────────
        llm_responses = await asyncio.gather(
            *[p.generate_response(prompt=effective_prompt, temperature=payload.temperature, max_tokens=payload.max_tokens)
              for p in active_providers],
            return_exceptions=False,
        )

        # Inject skipped providers
        active_names = {p.provider_name for p in active_providers}
        if analysis.routing_mode == "fast_single":
            for p in all_providers:
                if p.provider_name not in active_names:
                    llm_responses = list(llm_responses) + [LLMResponse(
                        provider_name=p.provider_name, model_name=p.model_name,
                        response_text=f"⏭️ Skipped (Fast-Path Routing) — Low-complexity {analysis.intent} query.",
                        latency_ms=0.0, success=False, error_message="fast_single routing",
                    )]

        # ── 6. Semantic evaluation with consensus ─────────────────────────────
        candidates, winner, selection_reason = await EvaluatorService.evaluate_and_rank_async(prompt, list(llm_responses))

        winning_provider = winner.provider_name if any(c.success for c in candidates) else "None"
        winning_model = winner.model_name if any(c.success for c in candidates) else "None"
        best_response = winner.response_text if any(c.success for c in candidates) else "No candidate responses generated."

        query_id = str(uuid.uuid4())
        created_timestamp = datetime.now(timezone.utc)

        await self._persist_query(
            db, query_id, prompt, winning_provider, winning_model,
            selection_reason, best_response, candidates, created_timestamp, analysis
        )

        # Build cache payload and write (non-blocking)
        cache_payload = {
            "query_id": query_id,
            "winning_provider": winning_provider,
            "winning_model": winning_model,
            "selection_reason": selection_reason,
            "final_response": best_response,
            "candidates": [c.model_dump() for c in candidates],
            "winner": {"provider": winning_provider, "model": winning_model},
        }
        asyncio.create_task(CacheService.set(prompt, cache_payload, settings.REDIS_CACHE_TTL_SECONDS))

        analysis_schema = QueryAnalysisResult(
            intent=analysis.intent, complexity=analysis.complexity,
            routing_mode=analysis.routing_mode, recommended_models=analysis.recommended_models,
            reason=analysis.reason, confidence=analysis.confidence,
            keyword_signals=analysis.keyword_signals,
            semantic_complexity_scores=analysis.semantic_complexity_scores,
        )

        rag_sources_schema = [
            RAGSource(chunk_id=c.chunk_id, doc_id=c.doc_id, filename=c.filename,
                      text=c.text, similarity=c.similarity, chunk_index=c.chunk_index)
            for c in rag_chunks
        ]

        return QueryResponse(
            query_id=query_id, prompt=prompt, winning_provider=winning_provider,
            winning_model=winning_model, selection_reason=selection_reason,
            best_response=best_response, candidates=candidates,
            created_at=created_timestamp, query_analysis=analysis_schema,
            rag_sources=rag_sources_schema if rag_sources_schema else None,
            cache_hit=False,
        )

    # ---------------------------------------------------------------------------
    # SSE streaming endpoint (POST /api/v1/query/stream)
    # ---------------------------------------------------------------------------

    async def execute_query_stream(self, payload: QueryRequest) -> AsyncGenerator[str, None]:
        """
        Phase 3 SSE streaming pipeline:
          1. cache_hit → return immediately if cached.
          2. query_analyzed → NLP routing analysis.
          3. rag_retrieved → ChromaDB context chunks (if any).
          4. model_skipped / model_status / model_done → concurrent LLM fan-out.
          5. evaluation_done → scores, consensus, winner, DB write, cache write.
        """
        prompt = payload.prompt.strip()

        # ── 1. Cache check ────────────────────────────────────────────────────
        cached = await CacheService.get(prompt)
        if cached:
            logger.info(f"SSE cache HIT for prompt snippet: '{prompt[:60]}'")
            yield f"data: {json.dumps({'event': 'cache_hit', 'prompt': prompt, 'query_id': cached.get('query_id'), 'winning_provider': cached.get('winning_provider'), 'winning_model': cached.get('winning_model'), 'final_response': cached.get('final_response'), 'selection_reason': cached.get('selection_reason'), 'candidates': cached.get('candidates', []), 'evaluations': cached.get('evaluations', {}), 'rag_sources': cached.get('rag_sources', []), 'query_analysis': cached.get('query_analysis')})}\\n\\n"
            return

        all_providers = self.llm_manager.get_all_providers()
        provider_names = [p.provider_name for p in all_providers]

        # ── 2. NLP analysis → emit query_analyzed ────────────────────────────
        analysis = await QueryAnalyzer.analyze(prompt, provider_names)
        logger.info(f"SSE query analyzed: intent={analysis.intent}, complexity={analysis.complexity}, routing={analysis.routing_mode}")
        yield f"data: {json.dumps({'event': 'query_analyzed', 'intent': analysis.intent, 'complexity': analysis.complexity, 'routing_mode': analysis.routing_mode, 'recommended_models': analysis.recommended_models, 'reason': analysis.reason, 'confidence': analysis.confidence, 'keyword_signals': analysis.keyword_signals})}\\n\\n"

        # ── 3. RAG retrieval → emit rag_retrieved ─────────────────────────────
        rag_chunks: List[RAGChunk] = []
        try:
            rag_chunks = await RAGService.retrieve(
                prompt, top_k=settings.RAG_TOP_K, threshold=settings.RAG_SIMILARITY_THRESHOLD
            )
            if rag_chunks:
                sources_payload = [
                    {"filename": c.filename, "similarity": c.similarity, "chunk_index": c.chunk_index,
                     "text_preview": c.text[:200] + ("..." if len(c.text) > 200 else ""),
                     "doc_id": c.doc_id}
                    for c in rag_chunks
                ]
                yield f"data: {json.dumps({'event': 'rag_retrieved', 'sources_count': len(rag_chunks), 'sources': sources_payload, 'message': f'Retrieved {len(rag_chunks)} relevant chunk(s) from knowledge base.'})}\\n\\n"
                logger.info(f"RAG augmentation: {len(rag_chunks)} chunks retrieved")
        except Exception as e:
            logger.warning(f"RAG retrieval failed (non-fatal): {e}")

        # Augment prompt with retrieved context
        effective_prompt = build_augmented_prompt(prompt, rag_chunks) if rag_chunks else prompt

        # ── 4. Determine active vs skipped providers ──────────────────────────
        if analysis.routing_mode == "fast_single":
            active_providers = [p for p in all_providers if p.provider_name in analysis.recommended_models]
            if not active_providers:
                active_providers = all_providers[:1]
            skipped_providers = [p for p in all_providers if p.provider_name not in {ap.provider_name for ap in active_providers}]
        else:
            active_providers = all_providers
            skipped_providers = []

        # Emit model_skipped for fast_single bypassed providers
        llm_responses: List[LLMResponse] = []
        for p in skipped_providers:
            skip_msg = f"⏭️ Skipped — Fast-path routing: low-complexity {analysis.intent} query. Only {analysis.recommended_models[0] if analysis.recommended_models else 'fastest'} queried."
            yield f"data: {json.dumps({'event': 'model_skipped', 'provider': p.provider_name, 'model': p.model_name, 'message': skip_msg})}\\n\\n"
            llm_responses.append(LLMResponse(
                provider_name=p.provider_name, model_name=p.model_name,
                response_text=skip_msg, latency_ms=0.0, success=False,
                error_message="fast_single routing — skipped",
            ))

        # ── 5. Fan-out active providers via asyncio.Queue ─────────────────────
        queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

        async def run_provider_worker(provider: BaseLLMProvider) -> LLMResponse:
            async def handle_status(status_str: str, message_str: str):
                await queue.put({
                    "event": "model_status",
                    "provider": provider.provider_name,
                    "status": status_str,
                    "message": message_str,
                })

            await queue.put({
                "event": "model_status",
                "provider": provider.provider_name,
                "status": "generating",
                "message": f"Querying {provider.provider_name} ({provider.model_name}){' [RAG augmented]' if rag_chunks else ''}...",
            })

            try:
                resp = await provider.generate_response(
                    prompt=effective_prompt,
                    on_status=handle_status,
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                )
            except Exception as e:
                resp = LLMResponse(
                    provider_name=provider.provider_name, model_name=provider.model_name,
                    response_text=f"⚠️ [{provider.provider_name} Error]: {str(e)}",
                    latency_ms=0.0, success=False, error_message=str(e),
                )

            await queue.put({
                "event": "model_done",
                "provider": resp.provider_name,
                "model": resp.model_name,
                "response": resp.response_text,
                "latency_ms": resp.latency_ms,
                "success": resp.success,
                "error": resp.error_message,
            })
            return resp

        worker_tasks = [asyncio.create_task(run_provider_worker(p)) for p in active_providers]
        gather_task = asyncio.gather(*worker_tasks)

        # Stream events from queue until all workers complete
        while not gather_task.done() or not queue.empty():
            try:
                event_data = await asyncio.wait_for(queue.get(), timeout=0.1)
                yield f"data: {json.dumps(event_data)}\\n\\n"
                queue.task_done()
            except asyncio.TimeoutError:
                continue

        active_responses: List[LLMResponse] = await gather_task
        llm_responses = llm_responses + list(active_responses)

        # ── 6. Semantic evaluation with consensus ─────────────────────────────
        candidates, winner, selection_reason = await EvaluatorService.evaluate_and_rank_async(prompt, llm_responses)

        winning_provider = winner.provider_name if any(c.success for c in candidates) else "None"
        winning_model = winner.model_name if any(c.success for c in candidates) else "None"
        best_response = winner.response_text if any(c.success for c in candidates) else "No candidate responses generated. Check API keys in .env."

        # ── 7. Persist to SQLite ──────────────────────────────────────────────
        query_id = str(uuid.uuid4())
        created_timestamp = datetime.now(timezone.utc)
        try:
            async with AsyncSessionLocal() as db:
                await self._persist_query(
                    db, query_id, prompt, winning_provider, winning_model,
                    selection_reason, best_response, candidates, created_timestamp, analysis
                )
        except Exception as db_exc:
            logger.error(f"Error persisting streaming results to SQLite: {db_exc}", exc_info=True)

        # ── 8. Build + emit evaluation_done ───────────────────────────────────
        rag_sources_payload = [
            {"filename": c.filename, "similarity": c.similarity,
             "chunk_index": c.chunk_index, "text_preview": c.text[:200] + ("..." if len(c.text) > 200 else ""),
             "doc_id": c.doc_id}
            for c in rag_chunks
        ]

        eval_payload = {
            "event": "evaluation_done",
            "query_id": query_id,
            "prompt": prompt,
            "winner": {
                "provider": winning_provider,
                "model": winning_model,
                "total_score": winner.scores.total_score if any(c.success for c in candidates) else 0.0,
                "latency_ms": winner.latency_ms if any(c.success for c in candidates) else 0.0,
            },
            "winning_provider": winning_provider,
            "winning_model": winning_model,
            "final_response": best_response,
            "selection_reason": selection_reason,
            "candidates": [c.model_dump() for c in candidates],
            "evaluations": {
                c.provider_name: {
                    "model": c.model_name,
                    "scores": c.scores.model_dump(),
                    "is_winner": c.is_winner,
                    "latency_ms": c.latency_ms,
                    "consensus_score": c.scores.accuracy_confidence.details.get("consensus_score"),
                    "verification_flag": c.scores.accuracy_confidence.details.get("verification_flag"),
                    "success": c.success,
                }
                for c in candidates
            },
            "query_analysis": {
                "intent": analysis.intent,
                "complexity": analysis.complexity,
                "routing_mode": analysis.routing_mode,
                "recommended_models": analysis.recommended_models,
                "reason": analysis.reason,
            },
            "rag_sources": rag_sources_payload,
            "rag_augmented": len(rag_chunks) > 0,
            "cache_hit": False,
        }
        yield f"data: {json.dumps(eval_payload)}\\n\\n"

        # ── 9. Write to cache (non-blocking) ──────────────────────────────────
        asyncio.create_task(CacheService.set(prompt, eval_payload, settings.REDIS_CACHE_TTL_SECONDS))

    # ---------------------------------------------------------------------------
    # History retrieval
    # ---------------------------------------------------------------------------

    async def get_history(self, db: AsyncSession, limit: int = 20, offset: int = 0) -> HistoryResponse:
        """Fetch past queries with complete evaluation audit records."""
        total_stmt = select(func.count(QueryRecord.id))
        total_result = await db.execute(total_stmt)
        total_count = total_result.scalar_one_or_none() or 0

        stmt = (
            select(QueryRecord)
            .options(
                selectinload(QueryRecord.responses),
                selectinload(QueryRecord.evaluations),
            )
            .order_by(QueryRecord.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        result = await db.execute(stmt)
        records = result.scalars().all()

        items: List[HistoryItem] = []
        for rec in records:
            eval_map = {(e.provider_name, e.model_name): e for e in rec.evaluations}

            candidate_objs: List[CandidateResponse] = []
            for resp in rec.responses:
                e_data = eval_map.get((resp.provider_name, resp.model_name))
                if e_data and e_data.score_breakdown:
                    try:
                        breakdown = ScoreBreakdown(**e_data.score_breakdown)
                    except Exception:
                        breakdown = self._build_fallback_breakdown(e_data)
                elif e_data:
                    breakdown = self._build_fallback_breakdown(e_data)
                else:
                    zero_m = MetricDetail(score=0.0, weight=0.25, weighted_score=0.0, details={})
                    breakdown = ScoreBreakdown(relevance=zero_m, accuracy_confidence=zero_m, completeness=zero_m, clarity=zero_m, total_score=0.0)

                candidate_objs.append(CandidateResponse(
                    provider_name=resp.provider_name, model_name=resp.model_name,
                    response_text=resp.response_text, latency_ms=resp.latency_ms,
                    scores=breakdown, is_winner=resp.is_winner,
                    success=not resp.response_text.startswith("⚠️"),
                    error_message=None if not resp.response_text.startswith("⚠️") else resp.response_text,
                ))

            candidate_objs.sort(key=lambda c: c.scores.total_score, reverse=True)

            query_analysis = None
            if rec.query_intent and rec.routing_mode:
                try:
                    query_analysis = QueryAnalysisResult(
                        intent=rec.query_intent,
                        complexity=rec.query_complexity or "medium",
                        routing_mode=rec.routing_mode,
                        recommended_models=[],
                        reason=rec.routing_reason or "",
                        confidence=0.0,
                    )
                except Exception:
                    pass

            items.append(HistoryItem(
                query_id=rec.id, prompt=rec.prompt,
                winning_provider=rec.winning_provider, winning_model=rec.winning_model,
                selection_reason=rec.selection_reason, best_response=rec.best_response,
                candidates=candidate_objs, created_at=rec.created_at,
                query_analysis=query_analysis,
            ))

        return HistoryResponse(total=total_count, items=items)

    @staticmethod
    def _build_fallback_breakdown(e_data) -> ScoreBreakdown:
        return ScoreBreakdown(
            relevance=MetricDetail(score=e_data.relevance_score, weight=0.30, weighted_score=round(e_data.relevance_score * 0.30, 2), details={}),
            accuracy_confidence=MetricDetail(score=e_data.accuracy_confidence_score, weight=0.25, weighted_score=round(e_data.accuracy_confidence_score * 0.25, 2), details={}),
            completeness=MetricDetail(score=e_data.completeness_score, weight=0.25, weighted_score=round(e_data.completeness_score * 0.25, 2), details={}),
            clarity=MetricDetail(score=e_data.clarity_score, weight=0.20, weighted_score=round(e_data.clarity_score * 0.20, 2), details={}),
            total_score=e_data.total_score,
        )
