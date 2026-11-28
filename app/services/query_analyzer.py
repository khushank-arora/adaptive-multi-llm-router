"""NLP Query Analyzer & Adaptive Router.

Classifies problem difficulty by intent and semantic complexity (NOT prompt length),
routing easy factual queries to 1 model and moderate/difficult problems to all 3 models:

  1. Historical Semantic Match ('adaptive_single'):
     If cosine similarity >= 0.88 against a prior SQLite query with a clear winner
     (or user_rating == 1, excluding user_rating == -1), route directly to that winner.

  2. Complex / Coding / Algorithmic / Reasoning Detection FIRST (overrides prompt length):
     - Algorithmic, coding, system design, or analytical keywords/phrases
       ("solve", "leetcode", "backtracking", "dp", "design", "compare", etc.)
     - OR MiniLM embedding closer to complex coding/reasoning anchors than simple factual anchors
     -> Classifies complexity as 'high' or 'medium' and routes to 'multi_llm_eval' (all 3 models),
        regardless of how short the prompt is.

  3. Easy / Simple Factual Fast-Path ('fast_single'):
     Only when zero coding/reasoning triggers exist AND semantic similarity aligns closer
     to simple factual/definitional/greeting anchors -> complexity = 'low', routing_mode = 'fast_single'.
     Selects MLRouter prediction if router_model.joblib is trained, else Groq (if configured) or Gemini.
"""

from __future__ import annotations

import re
import logging
import asyncio
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Dict, Tuple

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HISTORICAL_MATCH_THRESHOLD = 0.88
HISTORICAL_LOOKBACK_LIMIT = 200

COMPLEX_TRIGGER_PHRASES = (
    "write a",
    "write an",
    "explain why",
    "step by step",
    "pros and cons",
    "trade-off",
    "trade off",
    "dynamic programming",
    "binary search",
    "linked list",
    "lru cache",
    "n queens",
    "n-queens",
    "time complexity",
    "space complexity",
    "system design",
    "how does",
)

ALGORITHMIC_PHRASES_OR_WORDS = {
    "solve", "leetcode", "hackerrank", "codeforces", "gfg", "dp",
    "backtracking", "recursion", "tree", "graph", "dfs", "bfs",
    "sorting", "complexity", "optimize", "algorithm", "queens",
}

COMPLEX_TRIGGER_WORDS = ALGORITHMIC_PHRASES_OR_WORDS | {
    "code", "implement", "design", "compare", "architecture", "debug",
    "refactor", "benchmark", "microservices", "memoization", "concurrency",
    "async", "c++", "python", "java", "golang", "rust", "javascript",
    "typescript", "sql", "fastapi", "kafka", "redis", "prove", "derive",
    "analyze", "evaluate", "contrast", "versus", "vs",
}

CODING_KEYWORDS = ALGORITHMIC_PHRASES_OR_WORDS | {
    "python", "javascript", "typescript", "java", "golang", "rust", "sql", "c++",
    "api", "fastapi", "flask", "django", "react", "function", "class",
    "data structure", "thread", "concurrent", "implement", "code", "debug",
    "refactor", "unittest", "pytest", "docker", "kubernetes", "microservice",
    "regex", "script", "loop", "decorator", "lambda", "generator",
    "comprehension", "cache",
}

REASONING_KEYWORDS = {
    "explain", "why", "how does", "compare", "difference", "trade-off",
    "pros and cons", "advantage", "disadvantage", "analyze", "evaluate",
    "reasoning", "logic", "consequence", "implication", "cause", "effect",
    "versus", "vs", "contrast", "assess", "judge", "argue", "philosophical",
    "ethical", "strategy", "approach", "decision", "architecture", "design",
}

FACTUAL_KEYWORDS = {
    "what is", "who is", "who invented", "who created", "who founded",
    "when did", "when was", "where is", "define", "definition",
    "capital of", "founded", "born", "died", "president", "prime minister",
    "population", "distance", "temperature", "formula", "year", "date",
    "history", "fact", "wikipedia", "how many", "how much",
}

# Pure trivia patterns ("Who invented Python?", "When was Java created?") should stay factual
FACTUAL_TRIVIA_PATTERNS = (
    r"^\s*(who|when)\s+(invented|created|founded|built|discovered|wrote)\b",
    r"^\s*what\s+(year|date)\s+was\b",
)

SIMPLE_FACTUAL_ANCHORS = [
    "What is the capital of France?",
    "Define HTTP or a basic technical term",
    "Who invented Python or who invented the telephone?",
    "Simple general knowledge question",
    "Hello, how are you?",
    "Simple arithmetic calculation like 2 + 2",
]

COMPLEXITY_ANCHORS = {
    "low": SIMPLE_FACTUAL_ANCHORS,
    "medium": [
        "Explain the difference between TCP and UDP with examples.",
        "Compare PostgreSQL and SQLite for a production API.",
        "How does garbage collection work in Python?",
        "What are the trade-offs between microservices and monolith?",
    ],
    "high": [
        "Solve LeetCode problem N-Queens using backtracking or dynamic programming.",
        "Design a scalable, fault-tolerant distributed message broker architecture using Kafka and Redis.",
        "Implement an LRU Cache in C++ or a DFS/BFS graph traversal algorithm with complexity analysis.",
        "Analyze the theoretical and practical differences between BERT, GPT-2 and T5 transformer architectures.",
    ],
}

# ---------------------------------------------------------------------------
# Lazy singleton model loader + prompt embedding cache
# ---------------------------------------------------------------------------

_model_singleton = None
_model_lock = asyncio.Lock()
_prompt_emb_cache: Dict[str, np.ndarray] = {}
_PROMPT_EMB_CACHE_MAX = 500


async def _get_model():
    """Lazily loads the all-MiniLM-L6-v2 model on first use, thread-safe."""
    global _model_singleton
    if _model_singleton is not None:
        return _model_singleton

    async with _model_lock:
        if _model_singleton is not None:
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


def _is_key_configured(key: Optional[str]) -> bool:
    if not key:
        return False
    clean = key.strip()
    return bool(clean) and not clean.lower().startswith("your_") and "placeholder" not in clean.lower()


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class QueryAnalysis:
    intent: Literal["coding", "reasoning", "factual", "general"]
    complexity: Literal["low", "medium", "high"]
    routing_mode: Literal["adaptive_single", "fast_single", "multi_llm_eval"]
    recommended_models: List[str]
    reason: str
    confidence: float = 0.0
    ml_routed: bool = False
    routing_source: Optional[str] = None      # historical_match | fast_path_nlp | ml_router | multi_llm_eval
    matched_similarity: Optional[float] = None
    keyword_signals: dict = field(default_factory=dict)
    semantic_complexity_scores: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# QueryAnalyzer
# ---------------------------------------------------------------------------

class QueryAnalyzer:
    """NLP Query Analyzer prioritizing problem difficulty/intent over prompt length."""

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\b[a-zA-Z0-9_+#]{2,}\b", text.lower())

    @staticmethod
    def _is_pure_trivia(prompt_lower: str) -> bool:
        return any(re.search(pat, prompt_lower) for pat in FACTUAL_TRIVIA_PATTERNS)

    @classmethod
    def _analyze_triggers(cls, prompt_lower: str, tokens: List[str]) -> dict:
        """Detect coding, algorithmic, and analytical signals regardless of prompt length."""
        is_trivia = cls._is_pure_trivia(prompt_lower)
        raw_words = set(re.findall(r"[a-zA-Z0-9_+#]+", prompt_lower))
        token_union = set(tokens) | raw_words

        phrase_hits = [p for p in COMPLEX_TRIGGER_PHRASES if p in prompt_lower]
        algo_hits = token_union & ALGORITHMIC_PHRASES_OR_WORDS
        trigger_word_hits = token_union & COMPLEX_TRIGGER_WORDS
        reasoning_hits = [p for p in REASONING_KEYWORDS if p in prompt_lower]

        # If it's pure biographical/date trivia ("Who invented Python?"), don't treat language name as coding
        if is_trivia and not phrase_hits and not algo_hits and not reasoning_hits:
            trigger_word_hits = set()

        has_complex_triggers = bool(phrase_hits or trigger_word_hits or reasoning_hits)
        is_hard_problem = bool(algo_hits or any(p in prompt_lower for p in ("dynamic programming", "lru cache", "n queens", "n-queens", "system design", "binary search", "linked list")))

        return {
            "has_complex_triggers": has_complex_triggers,
            "is_hard_problem": is_hard_problem,
            "is_trivia": is_trivia,
            "phrase_hits": phrase_hits,
            "algo_word_hits": sorted(algo_hits),
            "trigger_word_hits": sorted(trigger_word_hits),
            "reasoning_hits_list": reasoning_hits,
        }

    @classmethod
    def _detect_intent_keyword(cls, prompt_lower: str, tokens: List[str], trig_info: dict) -> tuple[str, dict]:
        """Fast intent detection prioritizing algorithmic/coding/reasoning over simple factual."""
        raw_words = set(re.findall(r"[a-zA-Z0-9_+#]+", prompt_lower))
        token_union = set(tokens) | raw_words

        coding_hits = len(token_union & CODING_KEYWORDS)
        if trig_info["is_trivia"] and not trig_info["phrase_hits"] and not trig_info["algo_word_hits"]:
            coding_hits = 0

        reasoning_hits = len(trig_info["reasoning_hits_list"])
        factual_hits = sum(1 for phrase in FACTUAL_KEYWORDS if phrase in prompt_lower)

        signals = {
            "coding_keyword_hits": coding_hits,
            "reasoning_keyword_hits": reasoning_hits,
            "factual_keyword_hits": factual_hits,
            "has_complex_triggers": trig_info["has_complex_triggers"],
            "is_hard_problem": trig_info["is_hard_problem"],
        }

        if coding_hits >= 1 or trig_info["is_hard_problem"]:
            return "coding", signals
        if reasoning_hits >= 1:
            return "reasoning", signals
        if factual_hits >= 1:
            return "factual", signals
        return "general", signals

    @classmethod
    async def _semantic_complexity_score(
        cls, prompt: str
    ) -> tuple[float, dict, Optional[np.ndarray], float, float]:
        """
        Embeds the prompt and compares cosine similarity against simple factual anchors
        vs moderate/high coding & reasoning anchors.
        Returns (semantic_score, details_dict, prompt_emb, sim_simple, sim_complex).
        """
        model = await _get_model()
        if model is None:
            return 0.5, {"error": "Model unavailable, defaulting to medium"}, None, 0.0, 0.5

        try:
            all_anchors = (
                COMPLEXITY_ANCHORS["low"]
                + COMPLEXITY_ANCHORS["medium"]
                + COMPLEXITY_ANCHORS["high"]
            )
            texts = [prompt] + all_anchors
            embeddings = await asyncio.to_thread(model.encode, texts, normalize_embeddings=True)

            prompt_emb = np.asarray(embeddings[0], dtype=np.float32)
            n_low = len(COMPLEXITY_ANCHORS["low"])
            n_mid = len(COMPLEXITY_ANCHORS["medium"])
            low_embs = embeddings[1 : 1 + n_low]
            mid_embs = embeddings[1 + n_low : 1 + n_low + n_mid]
            high_embs = embeddings[1 + n_low + n_mid :]

            # Use max/top-2 mean so strong anchor matches aren't diluted across unrelated anchors
            low_sims = sorted([_cosine_similarity(prompt_emb, e) for e in low_embs], reverse=True)
            mid_sims = sorted([_cosine_similarity(prompt_emb, e) for e in mid_embs], reverse=True)
            high_sims = sorted([_cosine_similarity(prompt_emb, e) for e in high_embs], reverse=True)

            sim_low = float(np.mean(low_sims[:2]))
            sim_mid = float(np.mean(mid_sims[:2]))
            sim_high = float(np.mean(high_sims[:2]))
            sim_complex = max(sim_mid, sim_high)

            total = max(sim_low + sim_mid + sim_high, 1e-6)
            semantic_score = (sim_low * 0.0 + sim_mid * 0.55 + sim_high * 1.0) / total

            return semantic_score, {
                "sim_to_low_anchors": round(sim_low, 4),
                "sim_to_medium_anchors": round(sim_mid, 4),
                "sim_to_high_anchors": round(sim_high, 4),
                "semantic_complexity_score": round(semantic_score, 4),
            }, prompt_emb, sim_low, sim_complex
        except Exception as exc:
            logger.warning(f"Semantic complexity scoring failed: {exc}")
            return 0.5, {"error": str(exc)}, None, 0.0, 0.5

    @classmethod
    async def _find_historical_match(
        cls,
        prompt_emb: Optional[np.ndarray],
        provider_names: List[str],
        db: Optional[AsyncSession],
    ) -> Optional[Tuple[str, float]]:
        """
        Compare incoming prompt embedding against past evaluated SQLite queries.
        Returns (winning_provider, similarity) if cosine_similarity >= 0.88 on a query
        with a clear winner (or user_rating == 1, excluding user_rating == -1).
        """
        if db is None or prompt_emb is None:
            return None

        model = await _get_model()
        if model is None:
            return None

        try:
            from app.models.database import QueryRecord
            stmt = select(QueryRecord).order_by(QueryRecord.created_at.desc()).limit(HISTORICAL_LOOKBACK_LIMIT)
            res = await db.execute(stmt)
            records = res.scalars().all()
        except Exception as exc:
            logger.warning(f"Historical semantic lookup skipped: {exc}")
            return None

        valid_set = set(provider_names)
        candidates = []
        for r in records:
            if not r.prompt or r.winning_provider not in valid_set:
                continue
            if r.user_rating == -1:
                continue
            is_clear_winner = (
                r.user_rating == 1
                or (
                    r.selection_reason != "seed"
                    and r.best_response
                    and not r.best_response.startswith("No candidate")
                )
            )
            if is_clear_winner:
                candidates.append(r)

        if not candidates:
            return None

        uncached_prompts = [
            c.prompt.strip() for c in candidates
            if c.prompt.strip() not in _prompt_emb_cache
        ]
        uncached_unique = list(dict.fromkeys(uncached_prompts))
        if uncached_unique:
            embs = await asyncio.to_thread(model.encode, uncached_unique, normalize_embeddings=True)
            for txt, emb in zip(uncached_unique, embs):
                if len(_prompt_emb_cache) >= _PROMPT_EMB_CACHE_MAX:
                    oldest_key = next(iter(_prompt_emb_cache))
                    del _prompt_emb_cache[oldest_key]
                _prompt_emb_cache[txt] = np.asarray(emb, dtype=np.float32)

        best_provider: Optional[str] = None
        best_sim: float = 0.0
        best_rating_bonus: int = -1

        for c in candidates:
            c_emb = _prompt_emb_cache.get(c.prompt.strip())
            if c_emb is None:
                continue
            sim = float(np.dot(prompt_emb, c_emb))
            if sim >= HISTORICAL_MATCH_THRESHOLD:
                rating_prio = 1 if c.user_rating == 1 else 0
                if (sim > best_sim + 0.01) or (abs(sim - best_sim) <= 0.01 and rating_prio > best_rating_bonus):
                    best_sim = sim
                    best_provider = c.winning_provider
                    best_rating_bonus = rating_prio

        if best_provider is not None:
            return best_provider, best_sim
        return None

    @staticmethod
    def _select_fastest_default_provider(provider_names: List[str]) -> str:
        """Select Groq if GROQ_API_KEY is set, otherwise Gemini, otherwise first configured."""
        cfg = get_settings()
        if "Groq" in provider_names and _is_key_configured(cfg.GROQ_API_KEY):
            return "Groq"
        if "Gemini" in provider_names:
            return "Gemini"
        return provider_names[0] if provider_names else "Groq"

    @classmethod
    async def analyze(
        cls,
        prompt: str,
        provider_names: Optional[List[str]] = None,
        db: Optional[AsyncSession] = None,
    ) -> QueryAnalysis:
        """
        Difficulty-first analysis & adaptive routing (independent of prompt size):
          1. Historical Semantic Match (>= 0.88) -> adaptive_single
          2. Complex / Algorithmic / Coding / Reasoning triggers OR higher similarity
             to complex anchors than simple factual anchors -> multi_llm_eval (all 3 models)
          3. Easy / Simple factual or general queries (zero coding/reasoning signals
             and closer to simple factual anchors) -> fast_single (1 model)
        """
        if provider_names is None:
            provider_names = ["Gemini", "Groq", "OpenRouter"]

        prompt_stripped = prompt.strip()
        prompt_lower = prompt_stripped.lower()
        tokens = cls._tokenize(prompt_stripped)

        # 1. Analyze intent & difficulty signals FIRST (independent of prompt word length)
        trig_info = cls._analyze_triggers(prompt_lower, tokens)
        intent, kw_signals = cls._detect_intent_keyword(prompt_lower, tokens, trig_info)
        semantic_score, sem_details, prompt_emb, sim_simple, sim_complex = await cls._semantic_complexity_score(prompt_stripped)

        # Step A: Historical Semantic Match (>= 0.88)
        hist_match = await cls._find_historical_match(prompt_emb, provider_names, db)
        if hist_match is not None:
            matched_provider, sim = hist_match
            sim_pct = round(sim * 100)
            est_complexity: Literal["low", "medium", "high"] = (
                "high" if trig_info["is_hard_problem"] else ("medium" if trig_info["has_complex_triggers"] else "low")
            )
            return QueryAnalysis(
                intent=intent,
                complexity=est_complexity,
                routing_mode="adaptive_single",
                recommended_models=[matched_provider],
                reason=f"Matched prior high-accuracy evaluation (similarity {sim_pct}%) — routed directly to {matched_provider}",
                confidence=round(min(1.0, sim), 3),
                ml_routed=False,
                routing_source="historical_match",
                matched_similarity=round(sim, 4),
                keyword_signals=kw_signals,
                semantic_complexity_scores=sem_details,
            )

        # Step B: Check Complex / Algorithmic / Coding / Reasoning Difficulty FIRST
        is_difficult_or_moderate = (
            trig_info["has_complex_triggers"]
            or intent in ("coding", "reasoning")
            or (sim_complex >= sim_simple)
        )

        if is_difficult_or_moderate:
            sim_high = sem_details.get("sim_to_high_anchors", 0.0)
            sim_mid = sem_details.get("sim_to_medium_anchors", 0.0)
            complexity: Literal["low", "medium", "high"] = (
                "high" if (trig_info["is_hard_problem"] or sim_high >= sim_mid or semantic_score >= 0.55) else "medium"
            )
            return QueryAnalysis(
                intent=intent,
                complexity=complexity,
                routing_mode="multi_llm_eval",
                recommended_models=list(provider_names),
                reason=(
                    f"Novel {complexity.upper()}-difficulty {intent.upper()} problem detected "
                    f"(semantic_score={semantic_score:.2f}) — Multi-LLM evaluation activated across all 3 models."
                ),
                confidence=round(min(1.0, max(0.65, semantic_score)), 3),
                ml_routed=False,
                routing_source="multi_llm_eval",
                matched_similarity=None,
                keyword_signals=kw_signals,
                semantic_complexity_scores=sem_details,
            )

        # Step C: Easy / Simple Factual or General Query ('fast_single')
        ml_prediction = None
        try:
            from app.services.ml_router import MLRouter
            ml_prediction = await MLRouter.predict(
                prompt_stripped,
                available_providers=provider_names,
                prompt_embedding=prompt_emb,
            )
        except Exception as ml_exc:
            logger.warning(f"MLRouter prediction skipped: {ml_exc}")

        if ml_prediction is not None:
            predicted_provider, ml_prob = ml_prediction
            recommended_models = [predicted_provider]
            ml_routed = True
            routing_source = "ml_router"
            confidence = round(ml_prob, 3)
        else:
            default_prov = cls._select_fastest_default_provider(provider_names)
            recommended_models = [default_prov]
            ml_routed = False
            routing_source = "fast_path_nlp"
            confidence = round(max(0.75, min(1.0, sim_simple + 0.3)), 3)

        return QueryAnalysis(
            intent=intent,
            complexity="low",
            routing_mode="fast_single",
            recommended_models=recommended_models,
            reason="Simple factual query detected by NLP Analyzer — routed to single fast model to save latency & quota.",
            confidence=confidence,
            ml_routed=ml_routed,
            routing_source=routing_source,
            matched_similarity=None,
            keyword_signals=kw_signals,
            semantic_complexity_scores=sem_details,
        )
