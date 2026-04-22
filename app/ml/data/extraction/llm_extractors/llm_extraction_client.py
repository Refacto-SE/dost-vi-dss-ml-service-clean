"""
LLM Extraction Client
Synchronous Ollama client for the document extraction pipeline.

Mirrors the async LLMClient in app.modules.evaluation.services.llm_client
but uses httpx.Client so it can be called from synchronous extraction code
without asyncio.run() hacks.
"""

import logging
import time
from typing import Optional

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


class LLMExtractionClient:
    """Synchronous client for the Ollama REST API, used during extraction."""

    def __init__(
        self,
        base_url: str = "",
        model: str = "",
        timeout: float = 0.0,
    ):
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.timeout = timeout or settings.ollama_timeout

        # TTL-based availability cache
        self._available: Optional[bool] = None
        self._checked_at: float = 0.0

    def check_available(self) -> bool:
        """Return (and cache) whether the Ollama server is reachable.

        The result is memoised for ``settings.llm_availability_ttl`` seconds.
        """
        now = time.monotonic()
        if (
            self._available is not None
            and now - self._checked_at < settings.llm_availability_ttl
        ):
            return self._available

        result = self.is_available()
        self._available = result
        self._checked_at = time.monotonic()
        if not result:
            logger.warning(
                "Ollama not reachable at %s — LLM extraction fallback will be skipped",
                self.base_url,
            )
        return result

    def reset_availability(self) -> None:
        """Force the TTL cache to expire so the next call re-checks Ollama."""
        self._checked_at = 0.0

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Send a prompt to Ollama and return the generated text.

        Args:
            prompt: User prompt.
            system_prompt: Optional system-level instruction.
            temperature: Sampling temperature (defaults to settings.llm_temperature).
            max_tokens: Maximum tokens to generate (defaults to settings.llm_max_tokens).

        Returns:
            Generated text, or None if the call fails or Ollama is unavailable.
        """
        if not self.check_available():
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
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                return data.get("response", "").strip()
        except httpx.ConnectError:
            logger.warning(
                "Ollama connection lost mid-request at %s — LLM extraction fallback skipped",
                self.base_url,
            )
            self._available = False
            return None
        except Exception as e:
            logger.warning("Ollama extraction generation failed: %s", e)
            return None

    def is_available(self) -> bool:
        """Check whether the Ollama server is reachable."""
        try:
            with httpx.Client(timeout=settings.llm_availability_timeout) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False


# Module-level singleton — created on first call to get_extraction_llm_client()
# so no client state is touched at import time.
_client: Optional[LLMExtractionClient] = None


def get_extraction_llm_client() -> LLMExtractionClient:
    """Return the module-level LLMExtractionClient singleton."""
    global _client
    if _client is None:
        _client = LLMExtractionClient()
    return _client
