"""API endpoint routes — Phase 3: adds document upload, cache management, and RAG-aware streaming."""

import io
import logging
from typing import Dict, Any
from fastapi import APIRouter, Depends, Query, UploadFile, File, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db_session
from app.controllers.query_controller import QueryController
from app.schemas.query_schema import (
    QueryRequest,
    QueryResponse,
    HistoryResponse,
    DocumentUploadResponse,
    DocumentListResponse,
)
from app.core.config import get_settings
from app.services.cache_service import CacheService
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Multi-LLM Query & Evaluation"])
controller = QueryController()
settings = get_settings()

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


# ---------------------------------------------------------------------------
# Query endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Query multiple LLMs synchronously, evaluate heuristically, and persist best response",
)
async def query_pipeline(
    payload: QueryRequest,
    db: AsyncSession = Depends(get_db_session),
) -> QueryResponse:
    """Executes the query across available LLMs and returns the evaluated winner."""
    return await controller.execute_query(payload, db)


@router.post(
    "/query/stream",
    summary="Real-time multi-LLM streaming evaluation via Server-Sent Events (SSE) — Phase 3: RAG + Cache",
)
async def query_pipeline_stream(payload: QueryRequest) -> StreamingResponse:
    """Streams real-time model events including cache_hit, rag_retrieved, and evaluation_done via SSE."""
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
# History endpoint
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


# ---------------------------------------------------------------------------
# Phase 3: Document / Knowledge Base endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload a document (.txt, .md, .pdf) to the RAG knowledge base",
    description=(
        "Chunks the document, embeds each chunk with all-MiniLM-L6-v2, and stores vectors in ChromaDB. "
        "Supported formats: .txt, .md, .pdf (text-based, not scanned images). Max 10 MB."
    ),
)
async def upload_document(
    file: UploadFile = File(..., description="Text, Markdown, or PDF file to ingest into ChromaDB."),
) -> DocumentUploadResponse:
    """Ingest a document into the RAG knowledge base."""
    import os
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large ({len(content) // 1024}KB). Maximum is {MAX_UPLOAD_BYTES // 1024}KB.",
        )
    if not content.strip():
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Uploaded file is empty.")
    try:
        chunks_stored = await RAGService.ingest_document(
            filename=file.filename or "document.txt",
            content_bytes=content,
            mime_type=file.content_type,
        )
        return DocumentUploadResponse(
            filename=file.filename or "document.txt",
            chunks_stored=chunks_stored,
            message=f"Successfully ingested '{file.filename}' into {chunks_stored} chunks.",
            success=True,
        )
    except Exception as e:
        logger.error(f"Document ingestion error: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List all documents in the RAG knowledge base",
)
async def list_documents() -> DocumentListResponse:
    docs = await RAGService.list_documents()
    return DocumentListResponse(total=len(docs), documents=docs)


@router.delete(
    "/documents/{doc_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a document from the RAG knowledge base by doc_id",
)
async def delete_document(doc_id: str) -> Dict[str, Any]:
    deleted = await RAGService.delete_document(doc_id)
    if deleted:
        return {"success": True, "message": f"Document {doc_id} deleted."}
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document {doc_id} not found.")


# ---------------------------------------------------------------------------
# Phase 3: Cache management
# ---------------------------------------------------------------------------

@router.delete(
    "/cache",
    status_code=status.HTTP_200_OK,
    summary="Clear the entire query result cache (Redis or in-memory)",
)
async def clear_cache() -> Dict[str, Any]:
    removed = await CacheService.clear_all()
    return {"success": True, "removed_entries": removed, "message": "Cache cleared."}


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@router.get(
    "/health",
    status_code=status.HTTP_200_OK,
    summary="Service Health Check — Providers, Cache, RAG",
)
async def health_check() -> Dict[str, Any]:
    active_providers = [
        {"provider": p.provider_name, "model": p.model_name, "is_available": p.is_available()}
        for p in controller.llm_manager.providers.values()
    ]
    cache_stats = await CacheService.stats()
    rag_stats = await RAGService.stats()
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "database": settings.DATABASE_URL.split(":///")[0],
        "providers": active_providers,
        "cache": cache_stats,
        "rag": rag_stats,
    }
