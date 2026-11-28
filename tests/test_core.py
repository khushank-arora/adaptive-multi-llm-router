"""Lightweight pytest suite covering adaptive_single routing (historical semantic match + ML confidence >= 0.65),
EvaluatorService scoring, and /api/v1/analytics schema.
"""

import os
import sys
import uuid
import asyncio
from datetime import datetime, timezone
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient

from app.main import app
from app.models.database import init_db, AsyncSessionLocal, QueryRecord
from app.services.query_analyzer import QueryAnalyzer
from app.services.evaluator_service import EvaluatorService
from app.services.llm_service import LLMResponse
from app.services.ml_router import MLRouter


def test_query_analyzer_routing():
    """
    Verify deterministic + NLP fast-path and adaptive routing:
      1) Short / simple factual prompts -> fast_single (1 model) even when untrained/empty DB
      2) Complex novel coding/design prompts -> multi_llm_eval (all 3 models)
      3) Historical semantic match >= 0.88 -> adaptive_single (1 model)
    """
    async def _run():
        await init_db()

        # 1. Cold-start easy factual/trivia queries (untrained MLRouter) -> fast_single (1 model)
        with patch.object(MLRouter, "predict", return_value=None):
            for simple_p in ("What is the capital of France?", "what is 2 +2", "Who invented Python?", "Define HTTP"):
                q_easy = await QueryAnalyzer.analyze(simple_p)
                assert q_easy.complexity == "low", f"{simple_p!r} should be low complexity"
                assert q_easy.routing_mode == "fast_single", f"{simple_p!r} should use fast_single"
                assert len(q_easy.recommended_models) == 1

            # 2. Short difficult/moderate algorithmic/coding prompts -> ALWAYS multi_llm_eval (3 models)
            for hard_p in (
                "solve leetcode problem n queens",
                "reverse a linked list",
                "Design an LRU Cache in C++ with O(1) get and put operations.",
            ):
                q_hard = await QueryAnalyzer.analyze(hard_p)
                assert q_hard.complexity in ("medium", "high"), f"{hard_p!r} got complexity={q_hard.complexity}"
                assert q_hard.routing_mode == "multi_llm_eval", f"{hard_p!r} should route to multi_llm_eval"
                assert len(q_hard.recommended_models) == 3

        # When MLRouter IS trained, fast_single picks the ML-predicted model
        async def _mock_ml(*args, **kwargs):
            return ("Gemini", 0.78)

        with patch.object(MLRouter, "predict", side_effect=_mock_ml):
            q_ml = await QueryAnalyzer.analyze("What is the capital of France?")
            assert q_ml.routing_mode == "fast_single"
            assert q_ml.recommended_models == ["Gemini"]
            assert q_ml.ml_routed is True

            # Complex prompt still fans out to all 3 models
            q_complex = await QueryAnalyzer.analyze(
                "Design a scalable distributed architecture with Kafka and Redis and compare trade-offs."
            )
            assert q_complex.routing_mode == "multi_llm_eval"
            assert len(q_complex.recommended_models) == 3

        # 3. Historical Semantic Match >= 0.88 -> adaptive_single
        unique_topic = f"quasar accretion disk physics {uuid.uuid4().hex[:6]}"
        hist_id = str(uuid.uuid4())
        async with AsyncSessionLocal() as db:
            db.add(QueryRecord(
                id=hist_id,
                prompt=f"Explain {unique_topic} simply",
                winning_provider="Gemini",
                winning_model="gemini-3.5-flash-lite",
                selection_reason="Clear winner",
                best_response="Quasar accretion disks emit intense radiation.",
                created_at=datetime.now(timezone.utc),
                user_rating=1,
            ))
            await db.commit()

            matched = await QueryAnalyzer.analyze(
                f"Explain {unique_topic} in simple terms",
                db=db,
            )
            assert matched.routing_mode == "adaptive_single"
            assert matched.recommended_models == ["Gemini"]
            assert matched.routing_source == "historical_match"
            assert "Matched prior high-accuracy evaluation" in matched.reason

        async with AsyncSessionLocal() as db:
            rec = await db.get(QueryRecord, hist_id)
            if rec:
                await db.delete(rec)
                await db.commit()

    asyncio.run(_run())


def test_evaluator_service_scoring():
    """Verify EvaluatorService ranks clear, complete code higher than hedged or failed responses."""
    prompt = "Write a Python function to compute Fibonacci with memoization."

    strong_resp = (
        "Here is an efficient memoized implementation in Python:\n\n"
        "```python\n"
        "def fib(n: int, memo: dict | None = None) -> int:\n"
        "    if memo is None:\n"
        "        memo = {}\n"
        "    if n in memo:\n"
        "        return memo[n]\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    memo[n] = fib(n - 1, memo) + fib(n - 2, memo)\n"
        "    return memo[n]\n"
        "```\n\n"
        "### Complexity\n"
        "- Time complexity: O(n)\n"
        "- Space complexity: O(n)"
    )
    weak_resp = "I might be wrong, maybe Fibonacci is related to numbers in Python, not sure."
    failed_resp = "⚠️ [Groq Error]: Missing API key."

    candidates, winner, reason = EvaluatorService.evaluate_and_rank(
        prompt,
        [
            LLMResponse("Gemini", "gemini-3.5-flash-lite", strong_resp, latency_ms=180.0, success=True),
            LLMResponse("OpenRouter", "openrouter/free", weak_resp, latency_ms=420.0, success=True),
            LLMResponse("Groq", "llama-3.3-70b-versatile", failed_resp, latency_ms=0.0, success=False, error_message="Missing key"),
        ],
    )

    assert winner.provider_name == "Gemini"
    assert winner.is_winner is True
    assert candidates[0].scores.total_score > candidates[1].scores.total_score
    assert candidates[2].scores.total_score == 0.0
    assert "Gemini" in reason


def test_analytics_endpoint_health_and_schema():
    """Verify GET /api/v1/analytics returns HTTP 200 and matches the AnalyticsResponse schema."""
    with TestClient(app) as client:
        res = client.get("/api/v1/analytics")
        assert res.status_code == 200
        data = res.json()

        for key in (
            "total_queries",
            "total_rated_queries",
            "positive_feedback_total",
            "negative_feedback_total",
            "ml_router_trained",
            "ml_router_samples",
            "ml_router_min_samples",
            "leaderboard",
        ):
            assert key in data, f"Missing expected analytics field: {key}"

        assert isinstance(data["leaderboard"], list)
        assert len(data["leaderboard"]) >= 3
        for item in data["leaderboard"]:
            for col in (
                "provider_name",
                "total_wins",
                "win_rate_pct",
                "avg_score",
                "avg_latency_ms",
                "positive_feedback_count",
                "total_evaluated",
            ):
                assert col in item, f"Missing leaderboard field: {col}"
