"""Lightweight Scikit-learn Adaptive Router (`app/services/ml_router.py`).

Uses `LogisticRegression` trained on:
  - 384-dim prompt embeddings from `all-MiniLM-L6-v2`
  - Query length & complexity numeric features (char len, word len, question count,
    coding/reasoning/factual keyword hit counts, complexity score)

Trained on historical SQLite query records (`winning_provider`) with higher sample
weights when `user_rating == 1` (Helpful). Saved to `models/router_model.joblib`.
Once trained (with at least 10 historical queries), `QueryAnalyzer` uses its prediction
in `fast_single` mode to route directly to the predicted best provider.
"""

from __future__ import annotations

import os
import re
import logging
import asyncio
from datetime import datetime, timezone
from typing import List, Optional, Tuple, Dict, Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.models.database import QueryRecord

logger = logging.getLogger(__name__)
settings = get_settings()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, settings.ML_ROUTER_MODEL_PATH)
VALID_PROVIDERS = {"Gemini", "Groq", "OpenRouter"}

CODING_WORDS = {
    "python", "javascript", "typescript", "java", "golang", "rust", "sql",
    "api", "fastapi", "flask", "django", "react", "function", "class",
    "algorithm", "recursion", "async", "implement", "code", "debug", "script",
}
REASONING_WORDS = {
    "explain", "why", "compare", "difference", "trade-off", "pros", "cons",
    "analyze", "evaluate", "reasoning", "architecture", "versus", "vs",
}
FACTUAL_WORDS = {
    "what is", "who is", "when did", "where is", "define", "capital of",
    "population", "year", "formula", "how many",
}


def _extract_numeric_features(prompt: str) -> np.ndarray:
    """Extract deterministic query length & complexity numeric features (6-dim)."""
    text = prompt.strip()
    text_lower = text.lower()
    tokens = re.findall(r"\b[a-zA-Z0-9_]{2,}\b", text_lower)
    token_set = set(tokens)

    char_len = min(len(text) / 500.0, 2.0)
    word_count = min(len(tokens) / 80.0, 2.0)
    q_marks = min(text.count("?") / 3.0, 1.0)
    coding_hits = min(len(token_set & CODING_WORDS) / 5.0, 1.0)
    reasoning_hits = min(sum(1 for w in REASONING_WORDS if w in text_lower) / 4.0, 1.0)
    factual_hits = min(sum(1 for w in FACTUAL_WORDS if w in text_lower) / 3.0, 1.0)

    return np.array(
        [char_len, word_count, q_marks, coding_hits, reasoning_hits, factual_hits],
        dtype=np.float32,
    )


async def _encode_prompts(prompts: List[str]) -> Optional[np.ndarray]:
    """Encode prompts using the shared all-MiniLM-L6-v2 singleton."""
    from app.services.query_analyzer import _get_model
    model = await _get_model()
    if model is None:
        return None
    embeddings = await asyncio.to_thread(model.encode, prompts, normalize_embeddings=True)
    return np.asarray(embeddings, dtype=np.float32)


def _build_feature_matrix(prompts: List[str], embeddings: np.ndarray) -> np.ndarray:
    """Concatenate prompt embeddings (N x 384) with numeric features (N x 6)."""
    numeric = np.vstack([_extract_numeric_features(p) for p in prompts])
    return np.hstack([embeddings, numeric])


# ---------------------------------------------------------------------------
# Singleton state
# ---------------------------------------------------------------------------
_router_bundle: Optional[Dict[str, Any]] = None
_router_lock = asyncio.Lock()


class MLRouter:
    """Scikit-learn adaptive provider predictor backed by joblib persistence."""

    MIN_SAMPLES = settings.ML_ROUTER_MIN_SAMPLES

    @classmethod
    def get_model_path(cls) -> str:
        return DEFAULT_MODEL_PATH

    @classmethod
    def _load_bundle_sync(cls) -> Optional[Dict[str, Any]]:
        global _router_bundle
        if _router_bundle is not None:
            return _router_bundle
        path = cls.get_model_path()
        if os.path.exists(path):
            try:
                bundle = joblib.load(path)
                if isinstance(bundle, dict) and "pipeline" in bundle and bundle.get("samples", 0) >= cls.MIN_SAMPLES:
                    _router_bundle = bundle
                    return _router_bundle
            except Exception as exc:
                logger.warning(f"Failed to load router model at {path}: {exc}")
        return None

    @classmethod
    def get_status(cls) -> Tuple[bool, int]:
        """Returns (is_trained, samples_used)."""
        bundle = cls._load_bundle_sync()
        if bundle is None:
            return False, 0
        return True, int(bundle.get("samples", 0))

    @classmethod
    async def train_from_db(cls, db: AsyncSession) -> Dict[str, Any]:
        """
        Train LogisticRegression on historical SQLite queries.
        Samples with `user_rating == 1` get weight 2.5; `user_rating == -1` get 0.5;
        unrated queries get weight 1.0. Requires >= 10 historical valid queries.
        """
        global _router_bundle

        stmt = select(QueryRecord).order_by(QueryRecord.created_at.asc())
        result = await db.execute(stmt)
        records = result.scalars().all()

        # Filter valid records where a real provider won
        valid_records = [
            r for r in records
            if r.prompt and r.prompt.strip() and r.winning_provider in VALID_PROVIDERS
        ]

        if len(valid_records) < cls.MIN_SAMPLES:
            return {
                "success": True,
                "trained": False,
                "samples_used": len(valid_records),
                "min_samples_required": cls.MIN_SAMPLES,
                "classes": [],
                "training_accuracy": None,
                "model_path": None,
                "message": (
                    f"Need at least {cls.MIN_SAMPLES} historical queries with valid winning providers "
                    f"to train the ML router (currently {len(valid_records)})."
                ),
            }

        prompts = [r.prompt.strip() for r in valid_records]
        labels = np.array([r.winning_provider for r in valid_records])

        weights = np.array([
            2.5 if r.user_rating == 1 else (0.5 if r.user_rating == -1 else 1.0)
            for r in valid_records
        ], dtype=np.float64)

        embeddings = await _encode_prompts(prompts)
        if embeddings is None:
            return {
                "success": False,
                "trained": False,
                "samples_used": len(valid_records),
                "min_samples_required": cls.MIN_SAMPLES,
                "classes": [],
                "training_accuracy": None,
                "model_path": None,
                "message": "Sentence-transformer model unavailable for embedding extraction.",
            }

        X = _build_feature_matrix(prompts, embeddings)
        unique_classes = sorted(set(labels.tolist()))

        def _fit_and_save() -> Tuple[Dict[str, Any], float]:
            if len(unique_classes) >= 2:
                clf = LogisticRegression(
                    max_iter=1000,
                    C=1.0,
                    class_weight="balanced",
                    random_state=42,
                )
            else:
                # Edge case: all historical queries won by a single provider
                clf = DummyClassifier(strategy="most_frequent")

            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", clf),
            ])
            pipeline.fit(X, labels, classifier__sample_weight=weights)
            acc = float(pipeline.score(X, labels, sample_weight=weights))

            model_path = cls.get_model_path()
            os.makedirs(os.path.dirname(model_path), exist_ok=True)

            bundle = {
                "pipeline": pipeline,
                "classes": [str(c) for c in pipeline.classes_],
                "samples": len(valid_records),
                "positive_weighted_samples": int(sum(1 for r in valid_records if r.user_rating == 1)),
                "training_accuracy": round(acc, 4),
                "trained_at": datetime.now(timezone.utc).isoformat(),
            }
            joblib.dump(bundle, model_path)
            return bundle, acc

        async with _router_lock:
            bundle, acc = await asyncio.to_thread(_fit_and_save)
            _router_bundle = bundle

        model_path = cls.get_model_path()
        logger.info(
            f"MLRouter trained on {len(valid_records)} queries "
            f"(classes={bundle['classes']}, acc={acc:.3f}) -> saved to {model_path}"
        )

        return {
            "success": True,
            "trained": True,
            "samples_used": len(valid_records),
            "min_samples_required": cls.MIN_SAMPLES,
            "classes": bundle["classes"],
            "training_accuracy": round(acc, 4),
            "model_path": settings.ML_ROUTER_MODEL_PATH,
            "message": (
                f"Trained Scikit-learn LogisticRegression router on {len(valid_records)} historical "
                f"queries (weighted accuracy {acc:.1%})."
            ),
        }

    @classmethod
    async def predict(
        cls,
        prompt: str,
        available_providers: Optional[List[str]] = None,
        prompt_embedding: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[str, float]]:
        """
        Predict the winning provider for `prompt` if a trained model (>=10 samples) exists.
        Returns (provider_name, probability) or None if untrained.
        """
        bundle = cls._load_bundle_sync()
        if bundle is None:
            return None

        pipeline: Pipeline = bundle["pipeline"]

        if prompt_embedding is None:
            emb_batch = await _encode_prompts([prompt.strip()])
            if emb_batch is None:
                return None
            prompt_embedding = emb_batch[0]

        X = _build_feature_matrix([prompt.strip()], prompt_embedding.reshape(1, -1))

        def _predict_sync():
            probs = pipeline.predict_proba(X)[0]
            classes = [str(c) for c in pipeline.classes_]
            pairs = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
            if available_providers:
                avail_set = set(available_providers)
                pairs = [(c, p) for c, p in pairs if c in avail_set]
            if not pairs:
                return None
            return pairs[0][0], float(pairs[0][1])

        return await asyncio.to_thread(_predict_sync)
