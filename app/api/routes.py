"""API endpoint routes for query execution, SSE streaming, feedback, analytics, and ML router training."""

import logging
from typing import Dict, Any
from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db_session
from app.controllers.query_controller import QueryController
from app.schemas.query_schema import (
    QueryRequest,
    QueryResponse,
    HistoryResponse,
    FeedbackRequest,
    FeedbackResponse,
    AnalyticsResponse,
    RouterTrainResponse,
)
from app.core.config import get_settings
from app.services.ml_router import MLRouter

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Multi-LLM Query & Evaluation"])
controller = QueryController()
settings = get_settings()


# ---------------------------------------------------------------------------
# Query endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Query multiple LLMs synchronously, evaluate with semantic consensus, and persist best response",
)
async def query_pipeline(
    payload: QueryRequest,
    db: AsyncSession = Depends(get_db_session),
) -> QueryResponse:
    """Executes the query across available LLMs and returns the evaluated winner."""
    return await controller.execute_query(payload, db)


@router.post(
    "/query/stream",
    summary="Real-time multi-LLM streaming evaluation via Server-Sent Events (SSE)",
)
async def query_pipeline_stream(payload: QueryRequest) -> StreamingResponse:
    """Streams NLP routing analysis, model completions, and semantic evaluation results via SSE."""
    return StreamingResponse(
        controller.execute_query_stream(payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# User Feedback, Analytics & ML Router endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/queries/{query_id}/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit user feedback rating (1 = Helpful, -1 = Not Helpful) for a query",
)
async def submit_feedback(
    query_id: str,
    payload: FeedbackRequest,
    db: AsyncSession = Depends(get_db_session),
) -> FeedbackResponse:
    """Record user helpfulness feedback on a persisted query."""
    return await controller.submit_feedback(query_id, payload.rating, db)


@router.get(
    "/analytics",
    response_model=AnalyticsResponse,
    status_code=status.HTTP_200_OK,
    summary="Live model performance leaderboard and ML router statistics",
)
async def get_analytics(
    db: AsyncSession = Depends(get_db_session),
) -> AnalyticsResponse:
    """Returns per-model wins, win rate %, avg evaluation score, avg latency, and positive feedback count."""
    return await controller.get_analytics(db)


@router.post(
    "/router/train",
    response_model=RouterTrainResponse,
    status_code=status.HTTP_200_OK,
    summary="Train Scikit-learn LogisticRegression adaptive router on historical SQLite queries",
)
async def train_ml_router(
    db: AsyncSession = Depends(get_db_session),
) -> RouterTrainResponse:
    """Trains and saves the adaptive router to models/router_model.joblib (requires >= 10 historical queries)."""
    return await controller.train_ml_router(db)


# ---------------------------------------------------------------------------
# History & Health endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/history",
    response_model=HistoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve query history and evaluation audit trail",
)
async def get_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db_session),
) -> HistoryResponse:
    return await controller.get_history(db, limit=limit, offset=offset)


@router.get(
    "/health",
    status_code=status.HTTP_200_OK,
    summary="Service Health Check — Providers, SQLite, and ML Router",
)
async def health_check() -> Dict[str, Any]:
    active_providers = [
        {"provider": p.provider_name, "model": p.model_name, "is_available": p.is_available()}
        for p in controller.llm_manager.providers.values()
    ]
    ml_trained, ml_samples = MLRouter.get_status()
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "database": settings.DATABASE_URL.split(":///")[0],
        "providers": active_providers,
        "ml_router": {
            "trained": ml_trained,
            "samples": ml_samples,
            "min_samples": MLRouter.MIN_SAMPLES,
        },
    }
