"""Application configuration management using Pydantic Settings."""

from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    # Project metadata
    PROJECT_NAME: str = "Adaptive Multi-LLM Evaluation System"
    VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api/v1"

    # Provider 1: Google Gemini (Free Tier)
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL_NAME: str = "gemini-2.5-flash"

    # Provider 2: Groq Cloud (Free Tier - Llama 3.3 70B Versatile)
    GROQ_API_KEY: Optional[str] = None
    GROQ_MODEL_NAME: str = "llama-3.3-70b-versatile"
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"

    # Provider 3: OpenRouter (Free Tier)
    OPENROUTER_API_KEY: Optional[str] = None
    OPENROUTER_MODEL_NAME: str = "openrouter/free"
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

    # Storage Settings (single self-contained SQLite database)
    DATABASE_URL: str = "sqlite+aiosqlite:///./mvp_data.db"

    # Adaptive ML Router Settings
    ML_ROUTER_MODEL_PATH: str = "models/router_model.joblib"
    ML_ROUTER_MIN_SAMPLES: int = 10

    # Server Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    """Retrieve cached application settings instance."""
    return Settings()
