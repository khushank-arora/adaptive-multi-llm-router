"""End-to-end integration, SSE streaming, feedback, analytics, and ML router unit tests."""

import json
import asyncio
import sys
import os
import uuid
from datetime import datetime, timezone

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from httpx import AsyncClient, ASGITransport
from app.main import app
from app.models.database import init_db, AsyncSessionLocal, QueryRecord
from app.services.evaluator_service import EvaluatorService
from app.services.llm_service import LLMResponse
from app.services.query_analyzer import QueryAnalyzer
from app.services.ml_router import MLRouter


async def test_evaluator_heuristics():
    print("[TEST] Running EvaluatorService heuristic unit tests (legacy sync)...")

    prompt = "Write a Python function to compute the Fibonacci sequence with memoization."

    good_code_response = (
        "Here is an efficient Python implementation using memoization:\n\n"
        "```python\n"
        "def fibonacci(n: int, memo: dict = None) -> int:\n"
        "    if memo is None:\n"
        "        memo = {}\n"
        "    if n in memo:\n"
        "        return memo[n]\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    memo[n] = fibonacci(n - 1, memo) + fibonacci(n - 2, memo)\n"
        "    return memo[n]\n"
        "```\n\n"
        "### Key Considerations:\n"
        "- **Time Complexity**: O(n) because each subproblem is computed once.\n"
        "- **Space Complexity**: O(n) due to recursion depth and dictionary storage.\n"
        "This function is fast, reliable, and handles edge cases properly."
    )

    vague_hedging_response = (
        "I might be wrong, but as an AI language model, I think maybe Fibonacci is a sequence. "
        "You can write it in Python, but I'm not entirely sure how memoization is done best."
    )

    failed_response = "⚠️ [Groq Configuration Notice]: GROQ_API_KEY is missing."

    r1 = LLMResponse("Gemini", "gemini-3.5-flash-lite", good_code_response, latency_ms=210.0, success=True)
    r2 = LLMResponse("OpenRouter", "openrouter/free", vague_hedging_response, latency_ms=350.0, success=True)
    r3 = LLMResponse("Groq", "llama-3.3-70b-versatile", failed_response, latency_ms=0.0, success=False, error_message="Missing key")

    candidates, winner, reason = EvaluatorService.evaluate_and_rank(prompt, [r1, r2, r3])

    assert winner.provider_name == "Gemini", f"Expected Gemini to win, got {winner.provider_name}"
    assert winner.scores.total_score > candidates[1].scores.total_score
    assert candidates[2].scores.total_score == 0.0
    print("[TEST] EvaluatorService heuristic unit tests passed!\n")


async def test_query_analyzer():
    print("[TEST] Running QueryAnalyzer routing unit tests...")

    r2 = await QueryAnalyzer.analyze("Write a Python function to compute Fibonacci sequence with memoization.")
    assert r2.intent == "coding"
    assert r2.routing_mode in ("multi_llm_eval", "adaptive_single")
    print(f"  -> Coding query: intent={r2.intent}, complexity={r2.complexity}, routing={r2.routing_mode} ✓")

    r3 = await QueryAnalyzer.analyze("Why do black holes cause time dilation and what are the trade-offs in general relativity?")
    assert r3.intent == "reasoning"
    assert r3.routing_mode in ("multi_llm_eval", "adaptive_single")
    print(f"  -> Reasoning query: intent={r3.intent}, complexity={r3.complexity}, routing={r3.routing_mode} ✓")

    print("[TEST] QueryAnalyzer routing tests passed!\n")


async def test_api_pipeline():
    print("[TEST] Running API pipeline, feedback, analytics & ML router tests...")

    await init_db()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Dashboard GET /
        res = await client.get("/")
        assert res.status_code == 200
        assert "Model Performance Leaderboard" in res.text
        assert "Retrain Router" in res.text
        assert "Knowledge Base" not in res.text
        print("  -> Visual Dashboard (GET /): OK, leaderboard & router UI verified, RAG panel removed.")

        # 2. Health check
        res = await client.get("/api/v1/health")
        assert res.status_code == 200
        health_data = res.json()
        assert health_data["status"] == "healthy"
        assert "ml_router" in health_data
        assert "cache" not in health_data
        assert "rag" not in health_data
        print("  -> Health Check: OK, ml_router reported, cache/rag stripped.")

        # 3. SSE Streaming Query
        print("  -> Running POST /api/v1/query/stream...")
        stream_res = await client.post(
            "/api/v1/query/stream",
            json={"prompt": "Explain quicksort vs mergesort trade-offs cleanly."},
            timeout=120.0,
        )
        assert stream_res.status_code == 200
        events = []
        for block in stream_res.text.split("\n\n"):
            line = block.strip()
            if line.startswith("data: "):
                try:
                    events.append(json.loads(line[6:].strip()))
                except Exception:
                    pass

        event_types = [e.get("event") for e in events]
        assert "query_analyzed" in event_types
        assert "evaluation_done" in event_types
        eval_event = next(e for e in events if e.get("event") == "evaluation_done")
        query_id = eval_event["query_id"]
        print(f"  -> SSE Stream OK! query_id={query_id}, winner={eval_event['winning_provider']}")

        # 4. Feedback endpoint
        fb_res = await client.post(f"/api/v1/queries/{query_id}/feedback", json={"rating": 1})
        assert fb_res.status_code == 200, f"Feedback failed: {fb_res.text}"
        assert fb_res.json()["user_rating"] == 1
        print(f"  -> Feedback POST OK: {fb_res.json()['message']}")

        # 404 on unknown query
        fb_404 = await client.post("/api/v1/queries/nonexistent-id/feedback", json={"rating": -1})
        assert fb_404.status_code == 404

        # 5. Analytics endpoint
        an_res = await client.get("/api/v1/analytics")
        assert an_res.status_code == 200
        an_data = an_res.json()
        assert an_data["total_queries"] >= 1
        assert an_data["positive_feedback_total"] >= 1
        assert len(an_data["leaderboard"]) >= 3
        print(f"  -> Analytics GET OK: total_queries={an_data['total_queries']}, pos_fb={an_data['positive_feedback_total']}")

        # 6. Seed additional rows if < 10 so we can verify ML Router training & prediction
        if an_data["total_queries"] < 10:
            async with AsyncSessionLocal() as db:
                samples = [
                    ("What is the capital of Japan?", "Groq", 1),
                    ("Define photosynthesis briefly.", "Groq", 1),
                    ("Who wrote Hamlet?", "Gemini", 1),
                    ("Write a binary search function in Python.", "Gemini", None),
                    ("Compare REST vs GraphQL APIs.", "OpenRouter", 1),
                    ("Explain how TCP handshake works.", "Gemini", -1),
                    ("What year was Python 3 released?", "Groq", 1),
                    ("Implement a decorator for caching in Python.", "OpenRouter", 1),
                    ("What is the boiling point of water in Celsius?", "Groq", 1),
                ]
                for p_txt, prov, rating in samples:
                    db.add(QueryRecord(
                        id=str(uuid.uuid4()),
                        prompt=p_txt,
                        winning_provider=prov,
                        winning_model="test-model",
                        selection_reason="seed",
                        best_response="seed response",
                        created_at=datetime.now(timezone.utc),
                        user_rating=rating,
                    ))
                await db.commit()

        train_res = await client.post("/api/v1/router/train")
        assert train_res.status_code == 200, f"Train failed: {train_res.text}"
        train_data = train_res.json()
        assert train_data["trained"] is True, f"Expected trained=True, got: {train_data}"
        assert train_data["samples_used"] >= 10
        assert os.path.exists(MLRouter.get_model_path())
        print(f"  -> ML Router Trained OK! samples={train_data['samples_used']}, acc={train_data['training_accuracy']}")

        # Verify QueryAnalyzer integrates MLRouter when confidence >= 0.65 (else multi_llm_eval)
        qa_after = await QueryAnalyzer.analyze("What is the capital of Germany?")
        assert qa_after.routing_mode in ("adaptive_single", "multi_llm_eval")
        print(f"  -> ML-checked query -> {qa_after.recommended_models} (routing={qa_after.routing_mode}, ml_routed={qa_after.ml_routed}) ✓")

    print("\n[TEST] All streamlined pipeline, analytics, feedback & ML router tests passed!\n")


async def main():
    await test_evaluator_heuristics()
    await test_query_analyzer()
    await test_api_pipeline()
    print("=" * 60)
    print("ALL TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
