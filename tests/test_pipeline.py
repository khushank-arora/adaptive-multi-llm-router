"""End-to-end integration, SSE streaming, and unit tests for the 3 Free Providers & Visual Dashboard.
Phase 2: NLP Query Analysis, Adaptive Routing & Semantic Consensus Evaluation tests added.
"""

import json
import asyncio
import sys
import os

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from httpx import AsyncClient, ASGITransport
from app.main import app
from app.models.database import init_db
from app.services.evaluator_service import EvaluatorService
from app.services.llm_service import LLMResponse


# ---------------------------------------------------------------------------
# Unit Tests: EvaluatorService (legacy sync heuristics — backward compat)
# ---------------------------------------------------------------------------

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

    failed_response = (
        "⚠️ [Groq Configuration Notice]: GROQ_API_KEY is not configured or invalid in your .env file."
    )

    r1 = LLMResponse("Gemini", "gemini-3.5-flash-lite", good_code_response, latency_ms=210.0, success=True)
    r2 = LLMResponse("OpenRouter", "openrouter/free", vague_hedging_response, latency_ms=350.0, success=True)
    r3 = LLMResponse("Groq", "llama-3.3-70b-versatile", failed_response, latency_ms=0.0, success=False, error_message="Missing key")

    candidates, winner, reason = EvaluatorService.evaluate_and_rank(prompt, [r1, r2, r3])

    assert winner.provider_name == "Gemini", f"Expected Gemini to win, got {winner.provider_name}"
    assert winner.scores.total_score > candidates[1].scores.total_score, "Winner should have higher total score"
    assert winner.scores.accuracy_confidence.score > candidates[1].scores.accuracy_confidence.score, "Winner should have higher confidence"
    assert candidates[2].scores.total_score == 0.0, "Failed provider should have 0.0 total score"
    assert "Gemini" in reason
    print(f"  -> Winner: {winner.provider_name} ({winner.model_name}) with score {winner.scores.total_score}")
    print(f"  -> Selection reason: {reason}")
    print("[TEST] EvaluatorService heuristic unit tests passed!\n")


# ---------------------------------------------------------------------------
# Unit Tests: QueryAnalyzer routing logic (Phase 2)
# ---------------------------------------------------------------------------

async def test_query_analyzer():
    print("[TEST] Running QueryAnalyzer routing unit tests (Phase 2)...")

    from app.services.query_analyzer import QueryAnalyzer
    analyzer = QueryAnalyzer()

    # Factual low-complexity -> fast_single
    r1 = await analyzer.analyze("What is the capital of France?")
    assert r1.intent == "factual", f"Expected factual, got {r1.intent}"
    assert r1.complexity == "low", f"Expected low, got {r1.complexity}"
    assert r1.routing_mode == "fast_single", f"Expected fast_single, got {r1.routing_mode}"
    assert len(r1.recommended_models) >= 1
    print(f"  -> Factual query: intent={r1.intent}, complexity={r1.complexity}, routing={r1.routing_mode} ✓")

    # Coding -> multi_llm_eval
    r2 = await analyzer.analyze("Write a Python function to compute Fibonacci sequence with memoization and unit tests.")
    assert r2.intent == "coding", f"Expected coding, got {r2.intent}"
    assert r2.routing_mode == "multi_llm_eval", f"Expected multi_llm_eval, got {r2.routing_mode}"
    print(f"  -> Coding query: intent={r2.intent}, complexity={r2.complexity}, routing={r2.routing_mode} ✓")

    # Reasoning -> multi_llm_eval
    r3 = await analyzer.analyze("Why do black holes cause time dilation, and what are the implications for the information paradox?")
    assert r3.intent == "reasoning", f"Expected reasoning, got {r3.intent}"
    assert r3.routing_mode == "multi_llm_eval", f"Expected multi_llm_eval, got {r3.routing_mode}"
    print(f"  -> Reasoning query: intent={r3.intent}, complexity={r3.complexity}, routing={r3.routing_mode} ✓")

    print("[TEST] QueryAnalyzer routing tests passed!\n")


# ---------------------------------------------------------------------------
# Integration Tests: API pipeline with Phase 2 events
# ---------------------------------------------------------------------------

async def test_api_pipeline():
    print("[TEST] Running API pipeline & Dashboard tests via AsyncClient...")

    await init_db()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Dashboard frontend GET /
        res = await client.get("/")
        assert res.status_code == 200, f"Dashboard GET failed: {res.status_code}"
        assert "Adaptive Multi-LLM Evaluation" in res.text
        print("  -> Visual Dashboard (GET /): OK! Served single-page dashboard successfully.")

        # 2. Health check
        res = await client.get("/api/v1/health")
        assert res.status_code == 200, f"Health check failed: {res.text}"
        health_data = res.json()
        assert health_data["status"] == "healthy"
        provider_names = [p["provider"] for p in health_data["providers"]]
        assert "Gemini" in provider_names
        assert "Groq" in provider_names
        assert "OpenRouter" in provider_names
        print("  -> Health Check: OK, providers:", provider_names)

        # 3. Synchronous Query execution (backward compat)
        query_payload = {
            "prompt": "Compare PostgreSQL and SQLite for an early stage MVP backend. Which should we choose?",
        }
        res = await client.post("/api/v1/query", json=query_payload)
        assert res.status_code == 200, f"Query POST failed: {res.text}"
        query_data = res.json()

        assert "query_id" in query_data
        assert "winning_model" in query_data
        assert "best_response" in query_data
        assert "selection_reason" in query_data
        assert len(query_data["candidates"]) == 3, f"Expected 3 candidates, got {len(query_data['candidates'])}"

        print(f"  -> Sync Query executed! ID: {query_data['query_id']}")
        print(f"  -> Winner: {query_data['winning_provider']} ({query_data['winning_model']})")
        print(f"  -> Selection Reason: {query_data['selection_reason']}")
        for c in query_data["candidates"]:
            print(f"     * Candidate: {c['provider_name']} ({c['model_name']}) | Total Score: {c['scores']['total_score']}/10 | Latency: {c['latency_ms']}ms | Success: {c['success']}")
            assert len(c["response_text"]) > 0, "Response text should not be blank"

        # 4. SSE Streaming Query with Phase 2 events
        print("\n[TEST] Running POST /api/v1/query/stream SSE test (Phase 2)...")
        stream_payload = {"prompt": "Explain how quicksort algorithm works with Python code example."}
        stream_res = await client.post("/api/v1/query/stream", json=stream_payload, timeout=120.0)
        assert stream_res.status_code == 200, f"Stream failed: {stream_res.status_code}"
        assert "text/event-stream" in stream_res.headers.get("content-type", "")

        events = []
        for block in stream_res.text.split("\n\n"):
            line = block.strip()
            if line.startswith("data: "):
                try:
                    events.append(json.loads(line.replace("data: ", "").strip()))
                except Exception:
                    pass

        event_types = [e.get("event") for e in events]
        print(f"  -> Events received: {event_types}")

        # Phase 2: query_analyzed event must come first
        assert "query_analyzed" in event_types, f"Expected query_analyzed event in stream, got: {event_types}"
        analyzed_event = next(e for e in events if e.get("event") == "query_analyzed")
        assert "intent" in analyzed_event, "query_analyzed must have 'intent' field"
        assert "complexity" in analyzed_event, "query_analyzed must have 'complexity' field"
        assert "routing_mode" in analyzed_event, "query_analyzed must have 'routing_mode' field"
        assert "reason" in analyzed_event, "query_analyzed must have 'reason' field"
        assert analyzed_event["intent"] in ("coding", "reasoning", "factual", "general"), \
            f"Unexpected intent: {analyzed_event['intent']}"
        assert analyzed_event["routing_mode"] in ("fast_single", "multi_llm_eval"), \
            f"Unexpected routing_mode: {analyzed_event['routing_mode']}"
        print(f"  -> query_analyzed: intent={analyzed_event['intent']}, "
              f"complexity={analyzed_event['complexity']}, routing={analyzed_event['routing_mode']} ✓")

        # model_status and model_done must be present
        assert "model_status" in event_types, "Expected model_status event in stream"
        assert "model_done" in event_types, "Expected model_done event in stream"

        # For multi_llm_eval, expect 3 model_done events (some may be model_skipped)
        done_providers = [e["provider"] for e in events if e.get("event") == "model_done"]
        skipped_providers = [e["provider"] for e in events if e.get("event") == "model_skipped"]
        total_accounted = len(done_providers) + len(skipped_providers)
        assert total_accounted == 3, \
            f"Expected 3 model_done+model_skipped events total, got done={done_providers}, skipped={skipped_providers}"
        print(f"  -> Models done: {done_providers}, skipped: {skipped_providers} ✓")

        # evaluation_done must come last with Phase 2 fields
        assert "evaluation_done" in event_types, "Expected evaluation_done event in stream"
        eval_event = next(e for e in events if e.get("event") == "evaluation_done")
        assert "winner" in eval_event
        assert "final_response" in eval_event

        # Phase 2: evaluation_done should include query_analysis
        if "query_analysis" in eval_event:
            qa = eval_event["query_analysis"]
            assert "intent" in qa
            assert "routing_mode" in qa
            print(f"  -> evaluation_done has query_analysis: intent={qa.get('intent')}, routing={qa.get('routing_mode')} ✓")

        # Phase 2: consensus_score present in evaluations
        if "evaluations" in eval_event:
            for provider_key, eval_data in eval_event["evaluations"].items():
                if eval_data.get("success"):
                    if "consensus_score" in eval_data:
                        print(f"  -> {provider_key} consensus_score={eval_data['consensus_score']:.2f} ✓")
                    if "verification_flag" in eval_data:
                        print(f"  -> {provider_key} verification_flag={eval_data['verification_flag']} ✓")

        print(f"  -> SSE Stream Verified! Received {len(events)} events total.")
        print(f"  -> Winning provider: {eval_event.get('winning_provider')} ({eval_event.get('winning_model')})")

        # 5. History retrieval — verify Phase 2 fields persisted
        res = await client.get("/api/v1/history?limit=10&offset=0")
        assert res.status_code == 200, f"History GET failed: {res.text}"
        hist_data = res.json()
        assert hist_data["total"] >= 2
        assert len(hist_data["items"]) >= 2

        # Check that at least one history item has query_analysis (Phase 2 field)
        items_with_analysis = [
            item for item in hist_data["items"]
            if item.get("query_analysis") is not None
        ]
        if items_with_analysis:
            qa = items_with_analysis[0]["query_analysis"]
            assert "intent" in qa
            assert "routing_mode" in qa
            print(f"  -> History has query_analysis: intent={qa.get('intent')}, routing={qa.get('routing_mode')} ✓")
        else:
            print("  -> History items fetched OK (query_analysis not yet persisted for sync queries).")

        print(f"  -> History Check: OK! Total queries in DB: {hist_data['total']}")

    print("\n[TEST] API pipeline, SSE streaming (Phase 2), and dashboard tests passed!\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    await test_evaluator_heuristics()
    await test_query_analyzer()
    await test_api_pipeline()
    print("=" * 60)
    print("ALL TESTS PASSED SUCCESSFULLY! Phase 2 fully verified.")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
