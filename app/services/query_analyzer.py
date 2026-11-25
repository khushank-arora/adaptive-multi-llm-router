"""NLP Query Analyzer & Adaptive Router for Phase 2.

Uses sentence-transformers (all-MiniLM-L6-v2, CPU-only) to:
  1. Detect prompt INTENT: coding | reasoning | factual | general
  2. Detect prompt COMPLEXITY: low | medium | high
  3. Decide ROUTING MODE:
       - 'fast_single'   → low-complexity factual prompts → route to single fastest provider
       - 'multi_llm_eval' → medium/high complexity, coding, reasoning → fan-out to all 3 models

The model is lazy-loaded on first use and cached as a module-level singleton
so the FastAPI lifespan never blocks startup.
"""

from __future__ import annotations

import re
import logging
import asyncio
from dataclasses import dataclass, field
from typing import List, Literal, Optional
from functools import lru_cache

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CODING_KEYWORDS = {
    "python", "javascript", "typescript", "java", "golang", "rust", "sql",
    "api", "fastapi", "flask", "django", "react", "function", "class",
    "algorithm", "data structure", "recursion", "memoization", "async",
    "thread", "concurrent", "implement", "code", "debug", "refactor",
    "unittest", "pytest", "docker", "kubernetes", "microservice", "regex",
    "script", "loop", "decorator", "lambda", "generator", "comprehension",
}

REASONING_KEYWORDS = {
    "explain", "why", "how does", "compare", "difference", "trade-off",
    "pros and cons", "advantage", "disadvantage", "analyze", "evaluate",
    "reasoning", "logic", "consequence", "implication", "cause", "effect",
    "versus", "vs", "contrast", "assess", "judge", "argue", "philosophical",
    "ethical", "strategy", "approach", "decision", "architecture",
}

FACTUAL_KEYWORDS = {
    "what is", "who is", "when did", "where is", "define", "definition",
    "capital of", "founded", "born", "died", "president", "prime minister",
    "population", "distance", "temperature", "formula", "year", "date",
    "history", "fact", "wikipedia", "how many", "how much",
}

# Complexity anchor phrases used for semantic similarity scoring
COMPLEXITY_ANCHORS = {
    "low": [
        "What is the capital of France?",
        "Define photosynthesis.",
        "Who invented the telephone?",
        "What year was Python created?",
    ],
    "medium": [
        "Explain the difference between TCP and UDP with examples.",
        "Compare PostgreSQL and SQLite for a production API.",
        "How does garbage collection work in Python?",
        "What are the trade-offs between microservices and monolith?",
    ],
    "high": [
        "Design a scalable, fault-tolerant distributed message broker architecture using Kafka and Redis.",
        "Implement a full async FastAPI microservice with JWT auth, rate limiting, and SQLAlchemy ORM.",
        "Analyze the theoretical and practical differences between BERT, GPT-2 and T5 transformer architectures.",
        "Compare and contrast Rust's ownership model with Go's garbage collector for systems programming.",
    ],
}

# ---------------------------------------------------------------------------
# Lazy singleton model loader
# ---------------------------------------------------------------------------

_model_singleton = None
_model_lock = asyncio.Lock()


async def _get_model():
    """Lazily loads the all-MiniLM-L6-v2 model on first use, thread-safe."""
    global _model_singleton
    if _model_singleton is not None:
        return _model_singleton

    async with _model_lock:
        if _model_singleton is not None:  # double-check after lock
            return _model_singleton
        logger.info("Loading sentence-transformer model 'all-MiniLM-L6-v2'...")
        try:
            from sentence_transformers import SentenceTransformer
            _model_singleton = await asyncio.to_thread(
                SentenceTransformer, "all-MiniLM-L6-v2"
            )
            logger.info("sentence-transformer model loaded successfully.")
        except Exception as exc:
            logger.error(f"Failed to load sentence-transformer model: {exc}")
            _model_singleton = None
        return _model_singleton


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D numpy vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class QueryAnalysis:
    intent: Literal["coding", "reasoning", "factual", "general"]
    complexity: Literal["low", "medium", "high"]
    routing_mode: Literal["fast_single", "multi_llm_eval"]
    recommended_models: List[str]
    reason: str
    confidence: float = 0.0
    # Raw sub-scores for diagnostics
    keyword_signals: dict = field(default_factory=dict)
    semantic_complexity_scores: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# QueryAnalyzer
# ---------------------------------------------------------------------------

class QueryAnalyzer:
    """
    Phase 2 NLP Query Analyzer.

    Pipeline:
      1. Keyword-based intent detection (fast, deterministic)
      2. Complexity scoring via:
         a. Structural signals (token count, question marks, conjunctions)
         b. Semantic similarity to complexity anchor phrases using MiniLM
      3. Routing decision based on intent + complexity
    """

    # Minimum token length thresholds
    MEDIUM_TOKEN_THRESHOLD = 20
    HIGH_TOKEN_THRESHOLD = 50

    # Semantic similarity weight in complexity scoring
    SEMANTIC_WEIGHT = 0.6
    STRUCTURAL_WEIGHT = 0.4

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\b[a-zA-Z0-9_]{2,}\b", text.lower())

    @classmethod
    def _detect_intent_keyword(cls, prompt_lower: str, tokens: List[str]) -> tuple[str, dict]:
        """Fast keyword-based intent detection. Returns (intent, signals)."""
        token_set = set(tokens)

        coding_hits = len(token_set & CODING_KEYWORDS)
        reasoning_hits = sum(1 for phrase in REASONING_KEYWORDS if phrase in prompt_lower)
        factual_hits = sum(1 for phrase in FACTUAL_KEYWORDS if phrase in prompt_lower)

        signals = {
            "coding_keyword_hits": coding_hits,
            "reasoning_keyword_hits": reasoning_hits,
            "factual_keyword_hits": factual_hits,
        }

        # Priority: coding > reasoning > factual > general
        if coding_hits >= 2:
            return "coding", signals
        if reasoning_hits >= 2:
            return "reasoning", signals
        if factual_hits >= 1 and coding_hits == 0:
            return "factual", signals
        if coding_hits == 1:
            return "coding", signals
        if reasoning_hits == 1:
            return "reasoning", signals
        return "general", signals

    @classmethod
    def _structural_complexity_score(cls, prompt: str, tokens: List[str]) -> tuple[float, dict]:
        """
        Returns a 0.0–1.0 complexity score based on:
        - Token length (short → low, long → high)
        - Number of question marks / sub-questions
        - Presence of technical conjunctions (and, or, also, additionally, compare)
        - Bullet points or numbered lists
        """
        token_count = len(tokens)
        question_marks = prompt.count("?")
        conjunction_hits = len(re.findall(
            r"\b(and|also|additionally|furthermore|compare|contrast|versus|vs|while|whereas|however)\b",
            prompt.lower()
        ))
        has_list = bool(re.search(r"(\n\s*[-*•\d]|\d\.\s)", prompt))

        # Normalize token count into [0,1]
        if token_count <= cls.MEDIUM_TOKEN_THRESHOLD:
            token_score = 0.1
        elif token_count <= cls.HIGH_TOKEN_THRESHOLD:
            token_score = 0.5
        else:
            token_score = min(1.0, 0.5 + (token_count - cls.HIGH_TOKEN_THRESHOLD) / 100)

        # Question complexity
        q_score = min(1.0, question_marks * 0.25)

        # Conjunction complexity
        conj_score = min(1.0, conjunction_hits * 0.15)

        # List complexity
        list_score = 0.3 if has_list else 0.0

        combined = min(1.0, token_score * 0.5 + q_score * 0.2 + conj_score * 0.2 + list_score * 0.1)

        return combined, {
            "token_count": token_count,
            "question_marks": question_marks,
            "conjunction_hits": conjunction_hits,
            "has_list": has_list,
            "structural_score": round(combined, 3),
        }

    @classmethod
    async def _semantic_complexity_score(cls, prompt: str) -> tuple[float, dict]:
        """
        Embeds the prompt and computes cosine similarity against complexity anchors.
        Returns weighted average similarity to high/medium/low anchors → maps to 0.0–1.0.
        Falls back to 0.5 (medium) if model unavailable.
        """
        model = await _get_model()
        if model is None:
            return 0.5, {"error": "Model unavailable, defaulting to medium"}

        try:
            # Encode prompt + all anchor phrases
            all_anchors = (
                COMPLEXITY_ANCHORS["low"]
                + COMPLEXITY_ANCHORS["medium"]
                + COMPLEXITY_ANCHORS["high"]
            )
            texts = [prompt] + all_anchors

            embeddings = await asyncio.to_thread(model.encode, texts, normalize_embeddings=True)

            prompt_emb = embeddings[0]
            low_embs = embeddings[1 : 1 + len(COMPLEXITY_ANCHORS["low"])]
            mid_embs = embeddings[1 + len(COMPLEXITY_ANCHORS["low"]) : 1 + len(COMPLEXITY_ANCHORS["low"]) + len(COMPLEXITY_ANCHORS["medium"])]
            high_embs = embeddings[1 + len(COMPLEXITY_ANCHORS["low"]) + len(COMPLEXITY_ANCHORS["medium"]) :]

            sim_low = float(np.mean([_cosine_similarity(prompt_emb, e) for e in low_embs]))
            sim_mid = float(np.mean([_cosine_similarity(prompt_emb, e) for e in mid_embs]))
            sim_high = float(np.mean([_cosine_similarity(prompt_emb, e) for e in high_embs]))

            # Map to 0–1 complexity: low=0, mid=0.5, high=1.0, weighted by similarity
            total = sim_low + sim_mid + sim_high
            if total == 0:
                semantic_score = 0.5
            else:
                semantic_score = (sim_low * 0.0 + sim_mid * 0.5 + sim_high * 1.0) / total

            return semantic_score, {
                "sim_to_low_anchors": round(sim_low, 4),
                "sim_to_medium_anchors": round(sim_mid, 4),
                "sim_to_high_anchors": round(sim_high, 4),
                "semantic_complexity_score": round(semantic_score, 4),
            }
        except Exception as exc:
            logger.warning(f"Semantic complexity scoring failed: {exc}")
            return 0.5, {"error": str(exc)}

    @classmethod
    async def analyze(cls, prompt: str, provider_names: Optional[List[str]] = None) -> QueryAnalysis:
        """
        Full async analysis pipeline. Returns QueryAnalysis with intent,
        complexity, routing_mode, recommended_models and reasoning.
        """
        if provider_names is None:
            provider_names = ["Gemini", "Groq", "OpenRouter"]

        prompt_stripped = prompt.strip()
        prompt_lower = prompt_stripped.lower()
        tokens = cls._tokenize(prompt_stripped)

        # 1. Intent detection (keyword-based, fast)
        intent, kw_signals = cls._detect_intent_keyword(prompt_lower, tokens)

        # 2. Complexity scoring (structural + semantic in parallel)
        structural_score, struct_details = cls._structural_complexity_score(prompt_stripped, tokens)
        semantic_score, sem_details = await cls._semantic_complexity_score(prompt_stripped)

        # Combined complexity score (0–1)
        combined_score = (
            cls.STRUCTURAL_WEIGHT * structural_score
            + cls.SEMANTIC_WEIGHT * semantic_score
        )

        if combined_score < 0.25:
            complexity: Literal["low", "medium", "high"] = "low"
        elif combined_score < 0.60:
            complexity = "medium"
        else:
            complexity = "high"

        # 3. Routing decision
        # fast_single: only for low-complexity factual/general prompts
        if complexity == "low" and intent in ("factual", "general"):
            routing_mode: Literal["fast_single", "multi_llm_eval"] = "fast_single"
            # Route to Groq (fastest) for simple factual queries
            recommended_models = ["Groq"]
            reason = (
                f"Low-complexity {intent} query detected (score={combined_score:.2f}). "
                f"Fast-path routing to single lowest-latency provider (Groq) to minimize response time."
            )
        else:
            routing_mode = "multi_llm_eval"
            recommended_models = list(provider_names)
            complexity_note = {
                "low": "borderline low",
                "medium": "medium",
                "high": "high",
            }[complexity]
            reason = (
                f"Detected {intent.upper()} intent with {complexity_note} complexity "
                f"(score={combined_score:.2f}). "
                f"Multi-LLM evaluation activated to maximize answer quality and cross-model verification."
            )

        confidence = round(min(1.0, combined_score if routing_mode == "multi_llm_eval" else 1.0 - combined_score), 3)

        return QueryAnalysis(
            intent=intent,
            complexity=complexity,
            routing_mode=routing_mode,
            recommended_models=recommended_models,
            reason=reason,
            confidence=confidence,
            keyword_signals=kw_signals,
            semantic_complexity_scores={**struct_details, **sem_details},
        )
