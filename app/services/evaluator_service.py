"""Phase 2 Upgraded Evaluator: Heuristic + Semantic Alignment + Cross-Model Consensus.

Scoring metrics (all 0-10):
  1. Semantic Relevance   (Weight: 0.30) – cosine sim(prompt_emb, response_emb) via MiniLM
  2. Accuracy/Confidence  (Weight: 0.25) – hedging/refusal deductions, logical connectors, format compliance
  3. Completeness         (Weight: 0.25) – structural depth, multi-part coverage, word-count sweet-spot
  4. Clarity              (Weight: 0.20) – sentence length balance, markdown formatting elements
  + Cross-Model Consensus bonus/penalty applied to final score per candidate.
"""

import re
import logging
import asyncio
from typing import List, Dict, Any, Tuple, Optional

import numpy as np

from app.schemas.query_schema import MetricDetail, ScoreBreakdown, CandidateResponse
from app.services.llm_service import LLMResponse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared pattern lists
# ---------------------------------------------------------------------------

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
    "doesn't", "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had",
    "hadn't", "has", "hasn't", "have", "haven't", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "i", "if", "in", "into", "is", "isn't", "it", "its", "itself",
    "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
    "same", "shan't", "she", "should", "shouldn't", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "were", "weren't",
    "what", "when", "where", "which", "while", "who", "whom", "why", "with", "won't", "would",
    "wouldn't", "you", "your", "yours", "yourself", "yourselves",
}

HEDGING_PATTERNS = [
    r"\bi might be wrong\b",
    r"\bi(?:'m| am) not (?:entirely )?(?:sure|certain)\b",
    r"\bi think maybe\b",
    r"\bit could possibly be\b",
    r"\bas an ai language model\b",
    r"\bas an ai\b",
    r"\bi do not have (?:real-time|access to)\b",
    r"\bdon't quote me on this\b",
    r"\btake this with a grain of salt\b",
]

REFUSAL_PATTERNS = [
    r"\bi cannot fulfill\b",
    r"\bi am unable to (?:answer|assist|fulfill|provide)\b",
    r"\bi can't help with\b",
    r"\bas a responsible ai\b",
]

LOGICAL_INDICATORS = [
    r"\bbecause\b", r"\btherefore\b", r"\bspecifically\b",
    r"\bfor example\b", r"\bfor instance\b", r"\bin contrast\b",
    r"\bfurthermore\b", r"\bconsequently\b", r"\bdefined as\b", r"\bprimarily\b",
]

CONSENSUS_HIGH_THRESHOLD = 0.65
CONSENSUS_LOW_THRESHOLD  = 0.35


# ---------------------------------------------------------------------------
# Lazy model accessor (reuses query_analyzer singleton)
# ---------------------------------------------------------------------------

async def _get_embedding_model():
    """Get the shared MiniLM model from query_analyzer module (lazy singleton)."""
    try:
        from app.services.query_analyzer import _get_model
        return await _get_model()
    except Exception as exc:
        logger.warning(f"Could not load embedding model for evaluator: {exc}")
        return None


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# ---------------------------------------------------------------------------
# EvaluatorService
# ---------------------------------------------------------------------------

class EvaluatorService:
    """
    Phase 2 Multi-metric evaluation engine combining:
      - Semantic relevance via MiniLM embeddings
      - Structural heuristics (accuracy/confidence, completeness, clarity)
      - Cross-model consensus scoring & hallucination flagging
    """

    WEIGHT_RELEVANCE    = 0.30
    WEIGHT_ACCURACY     = 0.25
    WEIGHT_COMPLETENESS = 0.25
    WEIGHT_CLARITY      = 0.20

    CONSENSUS_MAX_BONUS   = 1.0
    CONSENSUS_MAX_PENALTY = 2.0

    @classmethod
    def extract_keywords(cls, text: str) -> List[str]:
        words = re.findall(r"\b[a-zA-Z0-9_\-]{2,}\b", text.lower())
        return [w for w in words if w not in STOPWORDS]

    # ---------------------------------------------------------------------------
    # 1. Semantic Relevance (embedding-based, with keyword fallback)
    # ---------------------------------------------------------------------------

    @classmethod
    async def evaluate_semantic_relevance(
        cls, prompt: str, response: str, model
    ) -> Tuple[float, Dict[str, Any]]:
        if not response.strip():
            return 0.0, {"method": "empty_response"}

        if model is None:
            return cls._keyword_relevance_fallback(prompt, response)

        try:
            embeddings = await asyncio.to_thread(
                model.encode, [prompt, response[:2000]], normalize_embeddings=True
            )
            sim = _cosine_similarity(embeddings[0], embeddings[1])
            score = max(2.0, sim * 10.0)
            return round(score, 2), {
                "method": "semantic_embedding",
                "cosine_similarity": round(sim, 4),
            }
        except Exception as exc:
            logger.warning(f"Semantic relevance embedding failed: {exc}")
            return cls._keyword_relevance_fallback(prompt, response)

    @classmethod
    def _keyword_relevance_fallback(cls, prompt: str, response: str) -> Tuple[float, Dict[str, Any]]:
        prompt_keywords = cls.extract_keywords(prompt)
        if not prompt_keywords:
            return 8.0, {"method": "keyword_fallback", "overlap_ratio": 1.0}

        response_text = response.lower()
        matched = set(kw for kw in set(prompt_keywords) if kw in response_text)
        overlap_ratio = len(matched) / max(len(set(prompt_keywords)), 1)
        score = overlap_ratio * 7.5

        first_quarter = response_text[: max(len(response_text) // 4, 150)]
        lead_matches = sum(1 for kw in set(prompt_keywords) if kw in first_quarter)
        lead_bonus = min(2.5, (lead_matches / max(len(set(prompt_keywords)), 1)) * 2.5)
        score = max(0.0, min(10.0, score + lead_bonus))

        return round(score, 2), {
            "method": "keyword_fallback",
            "overlap_ratio": round(overlap_ratio, 3),
            "lead_bonus": round(lead_bonus, 2),
        }

    # ---------------------------------------------------------------------------
    # 2. Accuracy & Confidence
    # ---------------------------------------------------------------------------

    @classmethod
    def evaluate_accuracy_confidence(cls, prompt: str, response: str) -> Tuple[float, Dict[str, Any]]:
        if not response.strip():
            return 0.0, {"reason": "Empty response"}

        response_lower = response.lower()
        score = 8.0
        diagnostics: Dict[str, Any] = {}

        hedging_found = [p for p in HEDGING_PATTERNS if re.search(p, response_lower)]
        score -= min(4.0, len(hedging_found) * 1.5)
        diagnostics["hedging_found"] = hedging_found

        refusal_found = [p for p in REFUSAL_PATTERNS if re.search(p, response_lower)]
        if refusal_found:
            score -= 5.0
            diagnostics["refusal_detected"] = True

        connectors_count = sum(1 for p in LOGICAL_INDICATORS if re.search(p, response_lower))
        score += min(1.5, connectors_count * 0.3)
        diagnostics["logical_connectors_count"] = connectors_count

        prompt_lower = prompt.lower()
        needs_code = any(k in prompt_lower for k in [
            "code", "python", "function", "sql", "json", "script", "implement", "fastapi"
        ])
        has_code_block = "```" in response
        if needs_code:
            if has_code_block:
                score += 1.0
                diagnostics["format_compliance"] = "Code block present (+1.0)"
            else:
                score -= 2.0
                diagnostics["format_compliance"] = "Code requested but no code block (-2.0)"

        return round(max(0.0, min(10.0, score)), 2), diagnostics

    # ---------------------------------------------------------------------------
    # 3. Completeness
    # ---------------------------------------------------------------------------

    @classmethod
    def evaluate_completeness(cls, prompt: str, response: str) -> Tuple[float, Dict[str, Any]]:
        if not response.strip():
            return 0.0, {"word_count": 0, "reason": "Empty response"}

        words = re.findall(r"\b\w+\b", response)
        word_count = len(words)

        if word_count < 20:
            length_score = 2.0
        elif word_count < 50:
            length_score = 5.0
        elif 50 <= word_count <= 650:
            length_score = 8.5
        elif 650 < word_count <= 1100:
            length_score = 8.0
        else:
            length_score = 6.5

        prompt_parts = [p.strip() for p in re.split(r"[?!;\n]|\band\b", prompt) if len(p.strip()) > 8]
        coverage_bonus = 0.0
        if len(prompt_parts) > 1:
            matched_parts = sum(
                1 for part in prompt_parts
                if any(kw in response.lower() for kw in cls.extract_keywords(part))
            )
            coverage_bonus = (matched_parts / len(prompt_parts)) * 1.5

        paragraphs = [p for p in response.split("\n\n") if p.strip()]
        structure_bonus = 0.5 if len(paragraphs) >= 2 else 0.0

        total_score = min(10.0, length_score + coverage_bonus + structure_bonus)
        return round(total_score, 2), {
            "word_count": word_count,
            "detected_prompt_parts": len(prompt_parts),
            "paragraphs_count": len(paragraphs),
        }

    # ---------------------------------------------------------------------------
    # 4. Clarity
    # ---------------------------------------------------------------------------

    @classmethod
    def evaluate_clarity(cls, response: str) -> Tuple[float, Dict[str, Any]]:
        if not response.strip():
            return 0.0, {"reason": "Empty response"}

        sentences = [s.strip() for s in re.split(r"[.!?]+", response) if len(s.strip()) > 3]
        if not sentences:
            return 3.0, {"reason": "No clear sentence structure"}

        avg_sentence_len = sum(len(s.split()) for s in sentences) / len(sentences)

        if 10 <= avg_sentence_len <= 25:
            readability_score = 8.0
        elif 6 <= avg_sentence_len < 10 or 25 < avg_sentence_len <= 35:
            readability_score = 6.5
        else:
            readability_score = 4.5

        formatting_bonus = 0.0
        if re.search(r"^#{1,4}\s", response, re.MULTILINE):
            formatting_bonus += 0.6
        if re.search(r"^\s*[-*•]\s", response, re.MULTILINE) or re.search(r"^\s*\d+\.\s", response, re.MULTILINE):
            formatting_bonus += 0.8
        if re.search(r"\*\*[^*]+\*\*", response):
            formatting_bonus += 0.4
        if "```" in response:
            formatting_bonus += 0.4

        total_score = min(10.0, readability_score + formatting_bonus)
        return round(total_score, 2), {
            "average_sentence_length": round(avg_sentence_len, 1),
            "sentences_count": len(sentences),
            "has_headers": bool(re.search(r"^#{1,4}\s", response, re.MULTILINE)),
            "has_bullets_or_numbered": bool(
                re.search(r"^\s*[-*•]\s", response, re.MULTILINE)
                or re.search(r"^\s*\d+\.\s", response, re.MULTILINE)
            ),
            "has_bolding": bool(re.search(r"\*\*[^*]+\*\*", response)),
            "has_code_blocks": "```" in response,
        }

    # ---------------------------------------------------------------------------
    # Cross-model consensus scoring
    # ---------------------------------------------------------------------------

    @classmethod
    async def compute_consensus_scores(
        cls,
        responses: List[LLMResponse],
        model,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compute pairwise cosine similarity between successful response embeddings.
        Returns per-provider consensus_score (0-10) and verification_flag.
        """
        successful = [(r.provider_name, r.response_text) for r in responses if r.success and r.response_text.strip()]

        result: Dict[str, Dict[str, Any]] = {}
        for r in responses:
            result[r.provider_name] = {
                "consensus_score": 5.0,
                "avg_pairwise_similarity": None,
                "verification_flag": None,
                "num_peers_compared": 0,
            }

        if model is None or len(successful) < 2:
            if len(successful) < 2:
                for prov, _ in successful:
                    result[prov]["verification_flag"] = "Single provider — consensus not applicable"
            return result

        try:
            names = [name for name, _ in successful]
            texts = [text[:2000] for _, text in successful]

            embeddings = await asyncio.to_thread(
                model.encode, texts, normalize_embeddings=True
            )

            n = len(embeddings)
            sim_matrix = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    sim_matrix[i][j] = _cosine_similarity(embeddings[i], embeddings[j])

            for idx, provider_name in enumerate(names):
                peer_sims = [sim_matrix[idx][j] for j in range(n) if j != idx]
                avg_sim = float(np.mean(peer_sims)) if peer_sims else 0.5
                consensus_score = round(min(10.0, avg_sim * 10.0), 2)

                if avg_sim >= CONSENSUS_HIGH_THRESHOLD:
                    flag = None
                elif avg_sim >= CONSENSUS_LOW_THRESHOLD:
                    flag = "Moderate consensus — minor divergence from peers"
                else:
                    flag = "Low consensus — potential hallucination or outlier response"

                result[provider_name] = {
                    "consensus_score": consensus_score,
                    "avg_pairwise_similarity": round(avg_sim, 4),
                    "verification_flag": flag,
                    "num_peers_compared": len(peer_sims),
                    "pairwise_similarities": {
                        names[j]: round(float(sim_matrix[idx][j]), 4)
                        for j in range(n) if j != idx
                    },
                }
        except Exception as exc:
            logger.warning(f"Consensus scoring failed: {exc}")

        return result

    # ---------------------------------------------------------------------------
    # Core async scoring
    # ---------------------------------------------------------------------------

    @classmethod
    async def score_response_async(
        cls, prompt: str, response_text: str, model
    ) -> ScoreBreakdown:
        rel_score, rel_meta = await cls.evaluate_semantic_relevance(prompt, response_text, model)
        acc_score, acc_meta = cls.evaluate_accuracy_confidence(prompt, response_text)
        comp_score, comp_meta = cls.evaluate_completeness(prompt, response_text)
        clar_score, clar_meta = cls.evaluate_clarity(response_text)

        weighted_total = round(
            rel_score  * cls.WEIGHT_RELEVANCE
            + acc_score  * cls.WEIGHT_ACCURACY
            + comp_score * cls.WEIGHT_COMPLETENESS
            + clar_score * cls.WEIGHT_CLARITY,
            2,
        )

        return ScoreBreakdown(
            relevance=MetricDetail(score=rel_score, weight=cls.WEIGHT_RELEVANCE, weighted_score=round(rel_score * cls.WEIGHT_RELEVANCE, 2), details=rel_meta),
            accuracy_confidence=MetricDetail(score=acc_score, weight=cls.WEIGHT_ACCURACY, weighted_score=round(acc_score * cls.WEIGHT_ACCURACY, 2), details=acc_meta),
            completeness=MetricDetail(score=comp_score, weight=cls.WEIGHT_COMPLETENESS, weighted_score=round(comp_score * cls.WEIGHT_COMPLETENESS, 2), details=comp_meta),
            clarity=MetricDetail(score=clar_score, weight=cls.WEIGHT_CLARITY, weighted_score=round(clar_score * cls.WEIGHT_CLARITY, 2), details=clar_meta),
            total_score=weighted_total,
        )

    # ---------------------------------------------------------------------------
    # Phase 2 main public API
    # ---------------------------------------------------------------------------

    @classmethod
    async def evaluate_and_rank_async(
        cls,
        prompt: str,
        llm_responses: List[LLMResponse],
    ) -> Tuple[List[CandidateResponse], "CandidateResponse", str]:
        """
        Phase 2 async evaluator:
          1. Load shared embedding model
          2. Score each response (semantic relevance + heuristics)
          3. Compute cross-model consensus scores
          4. Apply consensus bonus/penalty to total_score
          5. Select winner and generate interpretable selection reason
        """
        model = await _get_embedding_model()
        consensus_data = await cls.compute_consensus_scores(llm_responses, model)

        candidates: List[CandidateResponse] = []

        for resp in llm_responses:
            if not resp.success:
                zero_m = MetricDetail(score=0.0, weight=0.25, weighted_score=0.0, details={"error": resp.error_message})
                breakdown = ScoreBreakdown(
                    relevance=zero_m, accuracy_confidence=zero_m,
                    completeness=zero_m, clarity=zero_m, total_score=0.0,
                )
            else:
                breakdown = await cls.score_response_async(prompt, resp.response_text, model)

                # Apply consensus modifier
                cons = consensus_data.get(resp.provider_name, {})
                avg_sim = cons.get("avg_pairwise_similarity")

                if avg_sim is not None:
                    if avg_sim >= CONSENSUS_HIGH_THRESHOLD:
                        bonus = round(cls.CONSENSUS_MAX_BONUS * ((avg_sim - CONSENSUS_HIGH_THRESHOLD) / (1.0 - CONSENSUS_HIGH_THRESHOLD)), 2)
                        new_total = round(min(10.0, breakdown.total_score + bonus), 2)
                    elif avg_sim < CONSENSUS_LOW_THRESHOLD:
                        penalty = round(cls.CONSENSUS_MAX_PENALTY * ((CONSENSUS_LOW_THRESHOLD - avg_sim) / CONSENSUS_LOW_THRESHOLD), 2)
                        new_total = round(max(0.0, breakdown.total_score - penalty), 2)
                    else:
                        new_total = breakdown.total_score
                    breakdown = ScoreBreakdown(
                        relevance=breakdown.relevance, accuracy_confidence=breakdown.accuracy_confidence,
                        completeness=breakdown.completeness, clarity=breakdown.clarity, total_score=new_total,
                    )

            # Attach consensus metadata inside accuracy details for display
            cons_info = consensus_data.get(resp.provider_name, {})
            breakdown.accuracy_confidence.details["consensus_score"] = cons_info.get("consensus_score", 5.0)
            breakdown.accuracy_confidence.details["verification_flag"] = cons_info.get("verification_flag")
            breakdown.accuracy_confidence.details["avg_pairwise_similarity"] = cons_info.get("avg_pairwise_similarity")

            candidates.append(CandidateResponse(
                provider_name=resp.provider_name, model_name=resp.model_name,
                response_text=resp.response_text, latency_ms=resp.latency_ms,
                scores=breakdown, is_winner=False, success=resp.success, error_message=resp.error_message,
            ))

        successful_candidates = [c for c in candidates if c.success]
        if not successful_candidates:
            winner = candidates[0] if candidates else CandidateResponse(
                provider_name="None", model_name="None", response_text="No responses generated.",
                latency_ms=0, scores=ScoreBreakdown(
                    relevance=MetricDetail(score=0, weight=0.3, weighted_score=0, details={}),
                    accuracy_confidence=MetricDetail(score=0, weight=0.25, weighted_score=0, details={}),
                    completeness=MetricDetail(score=0, weight=0.25, weighted_score=0, details={}),
                    clarity=MetricDetail(score=0, weight=0.2, weighted_score=0, details={}),
                    total_score=0.0,
                ), is_winner=False, success=False,
            )
            return candidates, winner, (
                "All configured providers failed or are missing API keys. "
                "Review configuration notices on each model card below."
            )

        candidates.sort(key=lambda c: (1 if c.success else 0, c.scores.total_score, -c.latency_ms), reverse=True)
        winner = candidates[0]
        winner.is_winner = True

        failed_providers = [c.provider_name for c in candidates if not c.success]
        failed_note = f" (Note: {', '.join(failed_providers)} encountered errors)." if failed_providers else ""

        if len(successful_candidates) > 1:
            runner_up = candidates[1]
            diff = round(winner.scores.total_score - runner_up.scores.total_score, 2)
            advantages = []
            if winner.scores.relevance.score > runner_up.scores.relevance.score:
                advantages.append(f"higher semantic relevance ({winner.scores.relevance.score:.1f} vs {runner_up.scores.relevance.score:.1f})")
            if winner.scores.accuracy_confidence.score > runner_up.scores.accuracy_confidence.score:
                advantages.append(f"stronger accuracy ({winner.scores.accuracy_confidence.score:.1f} vs {runner_up.scores.accuracy_confidence.score:.1f})")
            if winner.scores.completeness.score > runner_up.scores.completeness.score:
                advantages.append(f"deeper completeness ({winner.scores.completeness.score:.1f} vs {runner_up.scores.completeness.score:.1f})")
            if winner.scores.clarity.score > runner_up.scores.clarity.score:
                advantages.append(f"superior clarity ({winner.scores.clarity.score:.1f} vs {runner_up.scores.clarity.score:.1f})")
            winner_flag = consensus_data.get(winner.provider_name, {}).get("verification_flag")
            if not winner_flag:
                advantages.append("strong cross-model consensus alignment")

            adv_str = ", ".join(advantages) if advantages else "well-balanced performance across all dimensions"
            reason = (
                f"{winner.provider_name} ({winner.model_name}) selected with score "
                f"{winner.scores.total_score}/10 (outperforming {runner_up.provider_name} by +{diff} pts). "
                f"Key drivers: {adv_str}.{failed_note}"
            )
        else:
            reason = (
                f"{winner.provider_name} ({winner.model_name}) selected as the sole successful candidate, "
                f"scoring {winner.scores.total_score}/10 at {winner.latency_ms:.0f}ms latency.{failed_note}"
            )

        return candidates, winner, reason

    # ---------------------------------------------------------------------------
    # Legacy sync API (backward compat with POST /api/v1/query)
    # ---------------------------------------------------------------------------

    @classmethod
    def evaluate_and_rank(
        cls,
        prompt: str,
        llm_responses: List[LLMResponse],
    ) -> Tuple[List[CandidateResponse], "CandidateResponse", str]:
        """Synchronous fallback evaluator (keyword-relevance only)."""
        candidates: List[CandidateResponse] = []

        for resp in llm_responses:
            if not resp.success:
                zero_m = MetricDetail(score=0.0, weight=0.25, weighted_score=0.0, details={"error": resp.error_message})
                breakdown = ScoreBreakdown(relevance=zero_m, accuracy_confidence=zero_m, completeness=zero_m, clarity=zero_m, total_score=0.0)
            else:
                rel_score, rel_meta = cls._keyword_relevance_fallback(prompt, resp.response_text)
                acc_score, acc_meta = cls.evaluate_accuracy_confidence(prompt, resp.response_text)
                comp_score, comp_meta = cls.evaluate_completeness(prompt, resp.response_text)
                clar_score, clar_meta = cls.evaluate_clarity(resp.response_text)
                weighted_total = round(rel_score * cls.WEIGHT_RELEVANCE + acc_score * cls.WEIGHT_ACCURACY + comp_score * cls.WEIGHT_COMPLETENESS + clar_score * cls.WEIGHT_CLARITY, 2)
                breakdown = ScoreBreakdown(
                    relevance=MetricDetail(score=rel_score, weight=cls.WEIGHT_RELEVANCE, weighted_score=round(rel_score * cls.WEIGHT_RELEVANCE, 2), details=rel_meta),
                    accuracy_confidence=MetricDetail(score=acc_score, weight=cls.WEIGHT_ACCURACY, weighted_score=round(acc_score * cls.WEIGHT_ACCURACY, 2), details=acc_meta),
                    completeness=MetricDetail(score=comp_score, weight=cls.WEIGHT_COMPLETENESS, weighted_score=round(comp_score * cls.WEIGHT_COMPLETENESS, 2), details=comp_meta),
                    clarity=MetricDetail(score=clar_score, weight=cls.WEIGHT_CLARITY, weighted_score=round(clar_score * cls.WEIGHT_CLARITY, 2), details=clar_meta),
                    total_score=weighted_total,
                )
            candidates.append(CandidateResponse(
                provider_name=resp.provider_name, model_name=resp.model_name,
                response_text=resp.response_text, latency_ms=resp.latency_ms,
                scores=breakdown, is_winner=False, success=resp.success, error_message=resp.error_message,
            ))

        successful_candidates = [c for c in candidates if c.success]
        if not successful_candidates:
            winner = candidates[0]
            winner.is_winner = False
            return candidates, winner, "All providers failed. Check API keys in .env."

        candidates.sort(key=lambda c: (1 if c.success else 0, c.scores.total_score, -c.latency_ms), reverse=True)
        winner = candidates[0]
        winner.is_winner = True

        failed_providers = [c.provider_name for c in candidates if not c.success]
        failed_note = f" (Note: {', '.join(failed_providers)} encountered errors)." if failed_providers else ""

        if len(successful_candidates) > 1:
            runner_up = candidates[1]
            diff = round(winner.scores.total_score - runner_up.scores.total_score, 2)
            advantages = []
            if winner.scores.relevance.score > runner_up.scores.relevance.score:
                advantages.append(f"higher keyword relevance ({winner.scores.relevance.score} vs {runner_up.scores.relevance.score})")
            if winner.scores.accuracy_confidence.score > runner_up.scores.accuracy_confidence.score:
                advantages.append(f"stronger accuracy ({winner.scores.accuracy_confidence.score} vs {runner_up.scores.accuracy_confidence.score})")
            if winner.scores.completeness.score > runner_up.scores.completeness.score:
                advantages.append(f"deeper completeness ({winner.scores.completeness.score} vs {runner_up.scores.completeness.score})")
            if winner.scores.clarity.score > runner_up.scores.clarity.score:
                advantages.append(f"superior clarity ({winner.scores.clarity.score} vs {runner_up.scores.clarity.score})")
            adv_str = ", ".join(advantages) if advantages else "well-balanced performance"
            reason = (
                f"{winner.provider_name} ({winner.model_name}) selected with score "
                f"{winner.scores.total_score}/10 (outperforming {runner_up.provider_name} by +{diff} pts). "
                f"Key drivers: {adv_str}.{failed_note}"
            )
        else:
            reason = (
                f"{winner.provider_name} ({winner.model_name}) selected as sole candidate, "
                f"scoring {winner.scores.total_score}/10.{failed_note}"
            )

        return candidates, winner, reason
