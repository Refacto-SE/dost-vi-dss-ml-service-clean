"""
LLM Client
Interfaces with a local Ollama instance for generating action items and summaries.
"""

import asyncio
import logging
import time
from typing import Optional

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


class LLMClient:
    """Async client for the Ollama REST API."""

    def __init__(
        self,
        base_url: str = "",
        model: str = "",
        timeout: float = 0.0,
    ):
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.timeout = timeout or settings.ollama_timeout

        # TTL-based availability cache: the result is reused until time have elapsed
        self._available: Optional[bool] = None
        self._checked_at: float = 0.0

        # is instantiated at import time or during server hot-reload).
        self._availability_lock: Optional[asyncio.Lock] = None

    def _get_lock(self) -> asyncio.Lock:
        """Return the availability lock, creating it lazily inside the running loop."""
        if self._availability_lock is None:
            self._availability_lock = asyncio.Lock()
        return self._availability_lock

    async def check_available(self) -> bool:
        """
        Return (and cache) whether the Ollama server is reachable.

        The result is memoised for ``settings.llm_availability_ttl`` seconds.
        Once the TTL expires the next call transparently re-checks Ollama and
        refreshes the cache — no external reset call is required.
        """
        now = time.monotonic()
        if (
            self._available is not None
            and now - self._checked_at < settings.llm_availability_ttl
        ):
            return self._available

        async with self._get_lock():
            # Double-check after acquiring the lock — another coroutine may have
            # already refreshed the cache while we were waiting.
            now = time.monotonic()
            if (
                self._available is not None
                and now - self._checked_at < settings.llm_availability_ttl
            ):
                return self._available

            self._available = await self.is_available()
            self._checked_at = time.monotonic()
            if not self._available:
                logger.warning(
                    f"Ollama not reachable at {self.base_url} — all LLM calls will be skipped for this evaluation request"
                )
            return self._available

    def reset_availability(self) -> None:
        """Force the TTL cache to expire so the next call re-checks Ollama.

        Prefer relying on the automatic TTL expiry in normal operation; this
        method is retained for testing and exceptional cases (e.g. a known
        server restart) where an immediate recheck is desired.
        """
        self._checked_at = 0.0

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """
        Send a prompt to Ollama and return the generated text.

        Performs a fast availability pre-check (cached) before attempting the
        full generate call, so a down Ollama server is detected within
        ``llm_availability_timeout``
        Args:
            prompt: User prompt
            system_prompt: Optional system-level instruction
            temperature: Sampling temperature (defaults to settings.llm_temperature)
            max_tokens: Maximum tokens to generate (defaults to settings.llm_max_tokens)

        Returns:
            Generated text, or None if the call fails
        """
        # Fast-path: skip the full generate call when Ollama is known unavailable.
        if not await self.check_available():
            return None

        if temperature is None:
            temperature = settings.llm_temperature
        if max_tokens is None:
            max_tokens = settings.llm_max_tokens

        url = f"{self.base_url}/api/generate"

        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                return data.get("response", "").strip()
        except httpx.ConnectError:
            logger.warning(
                f"Ollama connection lost mid-request at {self.base_url} — falling back to rule-based generation"
            )
            # Invalidate cache so the next request re-checks
            self._available = False
            return None
        except Exception as e:
            logger.warning(f"Ollama generation failed: {e}")
            return None

    async def is_available(self) -> bool:
        """Check whether the Ollama server is reachable."""
        try:
            async with httpx.AsyncClient(
                timeout=settings.llm_availability_timeout
            ) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False


# Lazily-initialized module-level singleton. Created on first call to
# get_llm_client() so that no LLMClient state (including the asyncio.Lock
# inside _get_lock) is touched at import time — safe for hot-reload and tests.
_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """Return the module-level LLMClient singleton, creating it on first call."""
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
