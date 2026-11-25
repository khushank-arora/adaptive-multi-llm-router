"""LLM Service providers for 3 100% Free LLMs: Gemini, Groq, and OpenRouter Free.
Features automatic model fallback on 503/429 spikes, real-time status callbacks,
and zero-dependency native httpx REST calls.
"""

import abc
import asyncio
import logging
import time
from typing import List, Optional, Dict, Any, Callable, Awaitable
from dataclasses import dataclass
import httpx

from app.core.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Internal normalized representation of a provider response."""
    provider_name: str
    model_name: str
    response_text: str
    latency_ms: float
    success: bool
    error_message: Optional[str] = None


class BaseLLMProvider(abc.ABC):
    """Abstract Base Class for all LLM providers."""

    def __init__(self, provider_name: str, model_name: str, api_key: Optional[str] = None):
        self.provider_name = provider_name
        self.model_name = model_name
        self.api_key = api_key

    def is_available(self) -> bool:
        """Return True if API key is present and not a placeholder."""
        if not self.api_key:
            return False
        clean = self.api_key.strip()
        if not clean or clean.lower().startswith("your_") or "placeholder" in clean.lower():
            return False
        return True

    @abc.abstractmethod
    async def generate_response(
        self,
        prompt: str,
        on_status: Optional[Callable[[str, str], Awaitable[None]]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Execute query generation against the target model asynchronously."""
        pass


class GeminiProvider(BaseLLMProvider):
    """
    Provider 1: Google Gemini (Free Tier)
    Uses official google-genai SDK.
    Features ordered automatic fallback across:
      ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"]
    Catches 503 (high demand) and 429 (rate limit) spikes, waits 1s, and retries with next model.
    Includes the exact successful model name in response metadata.
    """

    FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"]

    def __init__(self, model_name: Optional[str] = None, api_key: Optional[str] = None):
        cfg = get_settings()
        key = api_key or cfg.GEMINI_API_KEY
        model = model_name or cfg.GEMINI_MODEL_NAME
        super().__init__(provider_name="Gemini", model_name=model, api_key=key)

    async def generate_response(
        self,
        prompt: str,
        on_status: Optional[Callable[[str, str], Awaitable[None]]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        start_time = time.perf_counter()
        if not self.is_available():
            latency = (time.perf_counter() - start_time) * 1000
            err_msg = "GEMINI_API_KEY is not configured or invalid in your .env file."
            return LLMResponse(
                provider_name=self.provider_name,
                model_name=self.model_name,
                response_text=(
                    f"⚠️ [Gemini Configuration Notice]: {err_msg} "
                    f"Get a free API key at https://aistudio.google.com/ and set GEMINI_API_KEY in .env."
                ),
                latency_ms=round(latency, 2),
                success=False,
                error_message=err_msg,
            )

        try:
            from google import genai

            client = genai.Client(api_key=self.api_key)

            # Ordered fallback list as specified: ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"]
            models = list(self.FALLBACK_MODELS)
            # If user configured a specific active model not in list (and not retired gemini-2.5-flash), prepend it
            if self.model_name and self.model_name not in models and self.model_name != "gemini-2.5-flash":
                models.insert(0, self.model_name)

            last_error = None

            for idx, model_candidate in enumerate(models):
                if on_status:
                    if idx == 0:
                        await on_status("generating", f"Querying Gemini ({model_candidate})...")
                    else:
                        await on_status("retrying", f"503/429 high demand on previous model, switching to fallback model {model_candidate}...")

                try:
                    # Attempt generation via async client if available, else thread pool
                    try:
                        response = await client.aio.models.generate_content(
                            model=model_candidate,
                            contents=prompt,
                        )
                        text = response.text or ""
                    except AttributeError:
                        response = await asyncio.to_thread(
                            client.models.generate_content,
                            model=model_candidate,
                            contents=prompt,
                        )
                        text = response.text or ""

                    latency = (time.perf_counter() - start_time) * 1000
                    return LLMResponse(
                        provider_name=self.provider_name,
                        model_name=model_candidate,  # Exact model name that succeeded
                        response_text=text,
                        latency_ms=round(latency, 2),
                        success=True,
                    )
                except Exception as cand_exc:
                    last_error = cand_exc
                    err_str = str(cand_exc).lower()
                    is_retryable = (
                        "503" in err_str
                        or "429" in err_str
                        or "unavailable" in err_str
                        or "high demand" in err_str
                        or "resource_exhausted" in err_str
                        or "rate" in err_str
                        or "404" in err_str
                        or "not available" in err_str
                    )

                    if is_retryable and idx < len(models) - 1:
                        next_model = models[idx + 1]
                        logger.warning(
                            f"Gemini model {model_candidate} threw retryable error: {cand_exc}. "
                            f"Waiting 1s and falling back to {next_model}..."
                        )
                        if on_status:
                            await on_status("retrying", f"503/429 high demand on {model_candidate}, waiting 1s and switching to fallback {next_model}...")
                        await asyncio.sleep(1.0)
                        continue
                    else:
                        raise cand_exc

            raise last_error or Exception("All Gemini fallback models exhausted.")
        except Exception as exc:
            latency = (time.perf_counter() - start_time) * 1000
            logger.error(f"Gemini API execution error: {exc}", exc_info=True)
            return LLMResponse(
                provider_name=self.provider_name,
                model_name=self.model_name,
                response_text=f"⚠️ [Gemini API Error]: {str(exc)}",
                latency_ms=round(latency, 2),
                success=False,
                error_message=str(exc),
            )


class GroqProvider(BaseLLMProvider):
    """
    Provider 2: Groq Cloud (Free Tier)
    Uses high-speed httpx async client directly to avoid SDK dependency issues.
    Automatically routes to active Groq chat models (e.g. openai/gpt-oss-120b).
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        cfg = get_settings()
        key = api_key or cfg.GROQ_API_KEY
        model = model_name or cfg.GROQ_MODEL_NAME
        self.base_url = (base_url or cfg.GROQ_BASE_URL).rstrip("/")
        super().__init__(provider_name="Groq", model_name=model, api_key=key)

    async def generate_response(
        self,
        prompt: str,
        on_status: Optional[Callable[[str, str], Awaitable[None]]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        start_time = time.perf_counter()
        if not self.is_available():
            latency = (time.perf_counter() - start_time) * 1000
            err_msg = "GROQ_API_KEY is not configured or invalid in your .env file."
            return LLMResponse(
                provider_name=self.provider_name,
                model_name=self.model_name,
                response_text=(
                    f"⚠️ [Groq Configuration Notice]: {err_msg} "
                    f"Get a free high-speed API key at https://console.groq.com/keys and set GROQ_API_KEY in .env."
                ),
                latency_ms=round(latency, 2),
                success=False,
                error_message=err_msg,
            )

        if on_status:
            await on_status("generating", f"Querying Groq ({self.model_name})...")

        try:
            endpoint = f"{self.base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key.strip()}",
                "Content-Type": "application/json",
            }

            candidate_models = [self.model_name, "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
            candidate_models = list(dict.fromkeys(candidate_models))

            text = None
            resolved_model = self.model_name
            last_err_text = ""

            async with httpx.AsyncClient(timeout=30.0) as client:
                for idx, cand_m in enumerate(candidate_models):
                    if idx > 0 and on_status:
                        await on_status("retrying", f"Routing Groq to active model {cand_m}...")

                    payload = {
                        "model": cand_m,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": kwargs.get("temperature", 0.7),
                        "max_tokens": kwargs.get("max_tokens", 1024),
                    }
                    res = await client.post(endpoint, headers=headers, json=payload)
                    if res.status_code == 200:
                        data = res.json()
                        text = data["choices"][0]["message"]["content"]
                        resolved_model = cand_m
                        break
                    elif res.status_code == 404:
                        last_err_text = res.text
                        continue
                    else:
                        res.raise_for_status()

            if text is None:
                raise Exception(f"Groq API error: {last_err_text}")

            latency = (time.perf_counter() - start_time) * 1000
            return LLMResponse(
                provider_name=self.provider_name,
                model_name=resolved_model,
                response_text=text,
                latency_ms=round(latency, 2),
                success=True,
            )
        except Exception as exc:
            latency = (time.perf_counter() - start_time) * 1000
            logger.error(f"Groq API execution error: {exc}", exc_info=True)
            return LLMResponse(
                provider_name=self.provider_name,
                model_name=self.model_name,
                response_text=f"⚠️ [Groq API Error]: {str(exc)}",
                latency_ms=round(latency, 2),
                success=False,
                error_message=str(exc),
            )


class OpenRouterProvider(BaseLLMProvider):
    """
    Provider 3: OpenRouter (Free Tier)
    Uses native httpx async client directly to avoid SDK dependency issues.
    Routes to free tier models (e.g. openrouter/free).
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        cfg = get_settings()
        key = api_key or cfg.OPENROUTER_API_KEY
        model = model_name or cfg.OPENROUTER_MODEL_NAME
        self.base_url = (base_url or cfg.OPENROUTER_BASE_URL).rstrip("/")
        super().__init__(provider_name="OpenRouter", model_name=model, api_key=key)

    async def generate_response(
        self,
        prompt: str,
        on_status: Optional[Callable[[str, str], Awaitable[None]]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        start_time = time.perf_counter()
        if not self.is_available():
            latency = (time.perf_counter() - start_time) * 1000
            err_msg = "OPENROUTER_API_KEY is not configured or invalid in your .env file."
            return LLMResponse(
                provider_name=self.provider_name,
                model_name=self.model_name,
                response_text=(
                    f"⚠️ [OpenRouter Configuration Notice]: {err_msg} "
                    f"Get a free API key at https://openrouter.ai/keys and set OPENROUTER_API_KEY in .env."
                ),
                latency_ms=round(latency, 2),
                success=False,
                error_message=err_msg,
            )

        if on_status:
            await on_status("generating", f"Querying OpenRouter ({self.model_name})...")

        try:
            endpoint = f"{self.base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key.strip()}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:8000",
                "X-Title": "Adaptive Multi-LLM Evaluation System",
            }

            candidate_models = [self.model_name, "openrouter/free", "meta-llama/llama-3.3-70b-instruct:free"]
            candidate_models = list(dict.fromkeys(candidate_models))

            text = None
            resolved_model = self.model_name
            last_err_text = ""

            async with httpx.AsyncClient(timeout=45.0) as client:
                for cand_m in candidate_models:
                    payload = {
                        "model": cand_m,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": kwargs.get("temperature", 0.7),
                        "max_tokens": kwargs.get("max_tokens", 1024),
                    }
                    res = await client.post(endpoint, headers=headers, json=payload)
                    if res.status_code == 200:
                        data = res.json()
                        choices = data.get("choices", [])
                        if choices:
                            msg = choices[0].get("message", {})
                            content = msg.get("content") or msg.get("reasoning") or ""
                            text = content.strip()
                        else:
                            text = ""
                        resolved_model = cand_m
                        break
                    else:
                        last_err_text = f"HTTP {res.status_code}: {res.text[:150]}"
                        if res.status_code in (404, 429, 502, 503):
                            continue
                        else:
                            break

            if text is None:
                raise Exception(f"OpenRouter API error: {last_err_text}")

            latency = (time.perf_counter() - start_time) * 1000
            return LLMResponse(
                provider_name=self.provider_name,
                model_name=resolved_model,
                response_text=text,
                latency_ms=round(latency, 2),
                success=True,
            )
        except Exception as exc:
            latency = (time.perf_counter() - start_time) * 1000
            logger.error(f"OpenRouter API execution error: {exc}", exc_info=True)
            return LLMResponse(
                provider_name=self.provider_name,
                model_name=self.model_name,
                response_text=f"⚠️ [OpenRouter API Error]: {str(exc)}",
                latency_ms=round(latency, 2),
                success=False,
                error_message=str(exc),
            )


class LLMServiceManager:
    """Manages the 3 real free LLM providers with concurrent query dispatch."""

    def __init__(self):
        self.providers: Dict[str, BaseLLMProvider] = {
            "gemini": GeminiProvider(),
            "groq": GroqProvider(),
            "openrouter": OpenRouterProvider(),
        }

    def get_all_providers(self) -> List[BaseLLMProvider]:
        """Return the 3 production providers."""
        return [
            self.providers["gemini"],
            self.providers["groq"],
            self.providers["openrouter"],
        ]

    async def query_all(
        self,
        prompt: str,
        include_mock: Optional[bool] = None,
        **kwargs: Any,
    ) -> List[LLMResponse]:
        """
        Query all 3 providers concurrently using asyncio.gather.
        Guaranteed to return 3 candidate results (with clear error messages for any missing keys or failures).
        """
        providers = self.get_all_providers()
        tasks = [p.generate_response(prompt, **kwargs) for p in providers]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        responses: List[LLMResponse] = []
        for provider, res in zip(providers, results):
            if isinstance(res, Exception):
                logger.error(f"Unexpected exception calling provider {provider.provider_name}: {res}")
                responses.append(
                    LLMResponse(
                        provider_name=provider.provider_name,
                        model_name=provider.model_name,
                        response_text=f"⚠️ [{provider.provider_name} Execution Error]: {str(res)}",
                        latency_ms=0.0,
                        success=False,
                        error_message=str(res),
                    )
                )
            elif isinstance(res, LLMResponse):
                responses.append(res)

        return responses
