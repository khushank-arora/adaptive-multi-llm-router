"""Query Controller orchestrating streamlined multi-LLM pipeline:
Query Analyzer (NLP + ML Router) -> Multi-LLM Execution -> Semantic Consensus Evaluator -> SQLite Persistence.
Also handles User Feedback, Live Model Analytics Leaderboard, and Scikit-learn ML Router training.
"""

import json
import uuid
import asyncio
import logging
from typing import List, Dict, Any, AsyncGenerator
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
    FeedbackResponse,
    ModelLeaderboardItem,
    AnalyticsResponse,
    RouterTrainResponse,
)
from app.services.llm_service import LLMServiceManager, BaseLLMProvider, LLMResponse
from app.services.evaluator_service import EvaluatorService
from app.services.query_analyzer import QueryAnalyzer
from app.services.ml_router import MLRouter
from app.models.database import (
    QueryRecord,
    ModelResponseRecord,
    EvaluationScoreRecord,
    AsyncSessionLocal,
)

logger = logging.getLogger(__name__)


class QueryController:
    """Orchestrates query execution, semantic evaluation, analytics, feedback, and ML routing."""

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
        Streamlined batch pipeline:
          1. NLP Query Analyzer (with ML router if trained)
          2. Multi-LLM Execution (or single provider in fast_single mode)
          3. Semantic Consensus Evaluator
          4. SQLite Persistence
        """
        prompt = payload.prompt.strip()
        all_providers = self.llm_manager.get_all_providers()
        provider_names = [p.provider_name for p in all_providers]

        analysis = await QueryAnalyzer.analyze(prompt, provider_names, db=db)
        logger.info(
            f"Query analyzed: intent={analysis.intent}, complexity={analysis.complexity}, "
            f"routing={analysis.routing_mode}, source={analysis.routing_source}, ml_routed={analysis.ml_routed}"
        )

        is_single_route = analysis.routing_mode in ("adaptive_single", "fast_single")
        if is_single_route:
            active_providers = [p for p in all_providers if p.provider_name in analysis.recommended_models]
            if not active_providers:
                active_providers = all_providers[:1]
        else:
            active_providers = all_providers

        llm_responses = list(await asyncio.gather(
            *[
                p.generate_response(
                    prompt=prompt,
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                )
                for p in active_providers
            ],
            return_exceptions=False,
        ))

        active_names = {p.provider_name for p in active_providers}
        selected_model = active_providers[0].provider_name if active_providers else "selected model"
        if is_single_route:
            skip_msg = (
                "Simple factual query detected by NLP Analyzer — routed to single fast model to save latency & quota."
                if analysis.routing_mode == "fast_single"
                else f"⏭️ Skipped — {selected_model} selected as more accurate for this query type"
            )
            for p in all_providers:
                if p.provider_name not in active_names:
                    llm_responses.append(LLMResponse(
                        provider_name=p.provider_name,
                        model_name=p.model_name,
                        response_text=f"⏭️ Skipped — {skip_msg}" if not skip_msg.startswith("⏭️") else skip_msg,
                        latency_ms=0.0,
                        success=False,
                        error_message=f"{analysis.routing_mode} routing",
                    ))

        candidates, winner, selection_reason = await EvaluatorService.evaluate_and_rank_async(prompt, llm_responses)

        winning_provider = winner.provider_name if any(c.success for c in candidates) else "None"
        winning_model = winner.model_name if any(c.success for c in candidates) else "None"
        best_response = winner.response_text if any(c.success for c in candidates) else "No candidate responses generated."

        query_id = str(uuid.uuid4())
        created_timestamp = datetime.now(timezone.utc)

        await self._persist_query(
            db, query_id, prompt, winning_provider, winning_model,
            selection_reason, best_response, candidates, created_timestamp, analysis
        )

        analysis_schema = QueryAnalysisResult(
            intent=analysis.intent,
            complexity=analysis.complexity,
            routing_mode=analysis.routing_mode,
            recommended_models=analysis.recommended_models,
            reason=analysis.reason,
            confidence=analysis.confidence,
            ml_routed=analysis.ml_routed,
            routing_source=analysis.routing_source,
            matched_similarity=analysis.matched_similarity,
            keyword_signals=analysis.keyword_signals,
            semantic_complexity_scores=analysis.semantic_complexity_scores,
        )

        return QueryResponse(
            query_id=query_id,
            prompt=prompt,
            winning_provider=winning_provider,
            winning_model=winning_model,
            selection_reason=selection_reason,
            best_response=best_response,
            candidates=candidates,
            created_at=created_timestamp,
            query_analysis=analysis_schema,
            user_rating=None,
        )

    # ---------------------------------------------------------------------------
    # SSE streaming endpoint (POST /api/v1/query/stream)
    # ---------------------------------------------------------------------------

    async def execute_query_stream(self, payload: QueryRequest) -> AsyncGenerator[str, None]:
        """
        Streamlined SSE streaming pipeline:
          1. QueryAnalyzer -> emit 'query_analyzed'
          2. fast_single bypassed providers -> emit 'model_skipped'
          3. Concurrent LLM execution -> emit 'model_status' / 'model_done'
          4. Semantic Consensus Evaluator -> SQLite persistence -> emit 'evaluation_done'
        """
        prompt = payload.prompt.strip()
        all_providers = self.llm_manager.get_all_providers()
        provider_names = [p.provider_name for p in all_providers]

        async with AsyncSessionLocal() as lookup_db:
            analysis = await QueryAnalyzer.analyze(prompt, provider_names, db=lookup_db)

        logger.info(
            f"SSE query analyzed: intent={analysis.intent}, complexity={analysis.complexity}, "
            f"routing={analysis.routing_mode}, source={analysis.routing_source}, ml_routed={analysis.ml_routed}"
        )

        yield f"data: {json.dumps({'event': 'query_analyzed', 'intent': analysis.intent, 'complexity': analysis.complexity, 'routing_mode': analysis.routing_mode, 'recommended_models': analysis.recommended_models, 'reason': analysis.reason, 'confidence': analysis.confidence, 'ml_routed': analysis.ml_routed, 'routing_source': analysis.routing_source, 'matched_similarity': analysis.matched_similarity, 'keyword_signals': analysis.keyword_signals})}\n\n"

        is_single_route = analysis.routing_mode in ("adaptive_single", "fast_single")
        if is_single_route:
            active_providers = [p for p in all_providers if p.provider_name in analysis.recommended_models]
            if not active_providers:
                active_providers = all_providers[:1]
            skipped_providers = [
                p for p in all_providers
                if p.provider_name not in {ap.provider_name for ap in active_providers}
            ]
        else:
            active_providers = all_providers
            skipped_providers = []

        selected_model = active_providers[0].provider_name if active_providers else "selected model"
        llm_responses: List[LLMResponse] = []
        for p in skipped_providers:
            skip_msg = (
                "Simple factual query detected by NLP Analyzer — routed to single fast model to save latency & quota."
                if analysis.routing_mode == "fast_single"
                else f"⏭️ Skipped — {selected_model} selected as more accurate for this query type"
            )
            yield f"data: {json.dumps({'event': 'model_skipped', 'provider': p.provider_name, 'model': p.model_name, 'selected_model': selected_model, 'message': skip_msg})}\n\n"
            llm_responses.append(LLMResponse(
                provider_name=p.provider_name,
                model_name=p.model_name,
                response_text=f"⏭️ Skipped — {skip_msg}" if not skip_msg.startswith("⏭️") else skip_msg,
                latency_ms=0.0,
                success=False,
                error_message=f"{analysis.routing_mode} routing — skipped",
            ))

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
                "message": f"Querying {provider.provider_name} ({provider.model_name})...",
            })

            try:
                resp = await provider.generate_response(
                    prompt=prompt,
                    on_status=handle_status,
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                )
            except Exception as e:
                resp = LLMResponse(
                    provider_name=provider.provider_name,
                    model_name=provider.model_name,
                    response_text=f"⚠️ [{provider.provider_name} Error]: {str(e)}",
                    latency_ms=0.0,
                    success=False,
                    error_message=str(e),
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

        while not gather_task.done() or not queue.empty():
            try:
                event_data = await asyncio.wait_for(queue.get(), timeout=0.1)
                yield f"data: {json.dumps(event_data)}\n\n"
                queue.task_done()
            except asyncio.TimeoutError:
                continue

        active_responses: List[LLMResponse] = await gather_task
        llm_responses = llm_responses + list(active_responses)

        candidates, winner, selection_reason = await EvaluatorService.evaluate_and_rank_async(prompt, llm_responses)

        winning_provider = winner.provider_name if any(c.success for c in candidates) else "None"
        winning_model = winner.model_name if any(c.success for c in candidates) else "None"
        best_response = winner.response_text if any(c.success for c in candidates) else "No candidate responses generated. Check API keys in .env."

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
                "ml_routed": analysis.ml_routed,
                "routing_source": analysis.routing_source,
                "matched_similarity": analysis.matched_similarity,
            },
        }
        yield f"data: {json.dumps(eval_payload)}\n\n"

    # ---------------------------------------------------------------------------
    # User Feedback
    # ---------------------------------------------------------------------------

    async def submit_feedback(self, query_id: str, rating: int, db: AsyncSession) -> FeedbackResponse:
        """Store user rating (1 or -1) for a specific query."""
        stmt = select(QueryRecord).where(QueryRecord.id == query_id)
        result = await db.execute(stmt)
        record = result.scalar_one_or_none()
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Query '{query_id}' not found.",
            )
        record.user_rating = rating
        await db.commit()
        label = "Helpful" if rating == 1 else "Not Helpful"
        return FeedbackResponse(
            query_id=query_id,
            user_rating=rating,
            message=f"Recorded feedback: {label}",
        )

    # ---------------------------------------------------------------------------
    # Live Analytics Leaderboard
    # ---------------------------------------------------------------------------

    async def get_analytics(self, db: AsyncSession) -> AnalyticsResponse:
        """Compute model leaderboard stats from SQLite historical records."""
        q_stmt = select(QueryRecord)
        q_res = await db.execute(q_stmt)
        queries = q_res.scalars().all()

        resp_stmt = select(ModelResponseRecord)
        resp_res = await db.execute(resp_stmt)
        responses = resp_res.scalars().all()

        eval_stmt = select(EvaluationScoreRecord)
        eval_res = await db.execute(eval_stmt)
        evals = eval_res.scalars().all()

        total_queries = len(queries)
        rated = [q for q in queries if q.user_rating is not None]
        pos_total = sum(1 for q in rated if q.user_rating == 1)
        neg_total = sum(1 for q in rated if q.user_rating == -1)

        # Build provider metrics starting with all configured providers
        providers = [p.provider_name for p in self.llm_manager.get_all_providers()]
        seen_providers = set(providers)
        for q in queries:
            if q.winning_provider and q.winning_provider != "None" and q.winning_provider not in seen_providers:
                providers.append(q.winning_provider)
                seen_providers.add(q.winning_provider)

        # Map skipped (query_id, provider_name) pairs so skipped fast_single stubs don't dilute latency/score averages
        skipped_pairs = {
            (r.query_id, r.provider_name)
            for r in responses
            if r.response_text and r.response_text.startswith("⏭️")
        }

        leaderboard: List[ModelLeaderboardItem] = []
        for prov in providers:
            wins = [q for q in queries if q.winning_provider == prov]
            win_count = len(wins)
            win_rate = round((win_count / total_queries) * 100.0, 1) if total_queries > 0 else 0.0
            pos_fb = sum(1 for q in wins if q.user_rating == 1)

            prov_evals = [
                e for e in evals
                if e.provider_name == prov and (e.query_id, e.provider_name) not in skipped_pairs
            ]
            avg_score = round(sum(e.total_score for e in prov_evals) / len(prov_evals), 2) if prov_evals else 0.0

            prov_resps = [
                r for r in responses
                if r.provider_name == prov
                and (r.query_id, r.provider_name) not in skipped_pairs
                and not (r.response_text and r.response_text.startswith("⚠️"))
            ]
            avg_latency = round(sum(r.latency_ms for r in prov_resps) / len(prov_resps), 1) if prov_resps else 0.0

            leaderboard.append(ModelLeaderboardItem(
                provider_name=prov,
                total_wins=win_count,
                win_rate_pct=win_rate,
                avg_score=avg_score,
                avg_latency_ms=avg_latency,
                positive_feedback_count=pos_fb,
                total_evaluated=len(prov_evals),
            ))

        leaderboard.sort(key=lambda item: (item.total_wins, item.avg_score), reverse=True)
        ml_trained, ml_samples = MLRouter.get_status()

        return AnalyticsResponse(
            total_queries=total_queries,
            total_rated_queries=len(rated),
            positive_feedback_total=pos_total,
            negative_feedback_total=neg_total,
            ml_router_trained=ml_trained,
            ml_router_samples=ml_samples,
            ml_router_min_samples=MLRouter.MIN_SAMPLES,
            leaderboard=leaderboard,
        )

    # ---------------------------------------------------------------------------
    # ML Router Training
    # ---------------------------------------------------------------------------

    async def train_ml_router(self, db: AsyncSession) -> RouterTrainResponse:
        """Train the Scikit-learn adaptive router using historical SQLite data."""
        res = await MLRouter.train_from_db(db)
        return RouterTrainResponse(**res)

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
                    breakdown = ScoreBreakdown(
                        relevance=zero_m, accuracy_confidence=zero_m,
                        completeness=zero_m, clarity=zero_m, total_score=0.0,
                    )

                candidate_objs.append(CandidateResponse(
                    provider_name=resp.provider_name,
                    model_name=resp.model_name,
                    response_text=resp.response_text,
                    latency_ms=resp.latency_ms,
                    scores=breakdown,
                    is_winner=resp.is_winner,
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
                query_id=rec.id,
                prompt=rec.prompt,
                winning_provider=rec.winning_provider,
                winning_model=rec.winning_model,
                selection_reason=rec.selection_reason,
                best_response=rec.best_response,
                candidates=candidate_objs,
                created_at=rec.created_at,
                query_analysis=query_analysis,
                user_rating=rec.user_rating,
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
