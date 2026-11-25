"""FastAPI application entrypoint and lifecycle management."""

import os
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse

from app.core.config import get_settings
from app.api.routes import router as api_router
from app.models.database import init_db

# Configure application logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

settings = get_settings()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(BASE_DIR, "static")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan event handler for database initialization and cleanup."""
    logger.info(f"Initializing {settings.PROJECT_NAME} (v{settings.VERSION})...")
    logger.info(f"Setting up database tables using: {settings.DATABASE_URL}")
    await init_db()
    logger.info("Database initialized successfully.")
    yield
    logger.info("Application shutdown completed.")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=(
        "Production MVP for the Adaptive Multi-LLM Evaluation and Intelligent Response Generation System. "
        "Dynamically queries 3 free-tier LLM providers (Gemini 2.5 Flash, Groq Llama 3.3 70B, OpenRouter Free), "
        "evaluates candidate responses across 4 core heuristic metrics (Relevance, Accuracy/Confidence, "
        "Completeness, Clarity), selects the winning response, and persists audit logs in SQLite."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for frontend or client integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static directory for assets if it exists
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Register API routes under /api/v1
app.include_router(api_router, prefix=settings.API_V1_PREFIX)


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    """Serve the single-page visual test frontend dashboard."""
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return RedirectResponse(url="/docs")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
