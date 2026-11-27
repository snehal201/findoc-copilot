"""Switchable LLM providers: local Ollama (default, free) or Claude via the Anthropic SDK."""
from __future__ import annotations

from typing import Protocol

import requests

from .config import settings


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def generate(self, system: str, user: str) -> str: ...


class OllamaLLM:
    """Local model served by Ollama (data never leaves the machine)."""

    def __init__(self, model: str | None = None, url: str | None = None, timeout: int = 300):
        self.model = model or settings.ollama_model
        self.url = (url or settings.ollama_url).rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{self.model}"

    def generate(self, system: str, user: str) -> str:
        try:
            resp = requests.post(
                f"{self.url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "options": {"temperature": 0.1},
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(
                f"Could not reach Ollama at {self.url} (model '{self.model}'). "
                "Is `ollama serve` running and the model pulled?"
            ) from exc
        return resp.json()["message"]["content"].strip()


class ClaudeLLM:
    """Claude via the official Anthropic SDK.

    Uses server-side refusal fallbacks ("default" routing) so a safety-classifier
    decline is retried on a fallback model inside the same call.
    """

    def __init__(self, model: str | None = None):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile
        self.model = model or settings.claude_model
        self.name = f"claude:{self.model}"

    def generate(self, system: str, user: str) -> str:
        anthropic = self._anthropic
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": "medium"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as exc:
            raise LLMError("Claude API key missing or invalid (set ANTHROPIC_API_KEY).") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Claude API rate limit reached, try again shortly.") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not connect to the Claude API.") from exc

        if response.stop_reason == "refusal":
            raise LLMError("The model declined to answer this request.")
        return "".join(b.text for b in response.content if b.type == "text").strip()


def get_llm(provider: str | None = None) -> LLM:
    provider = (provider or settings.llm_provider).lower()
    if provider == "ollama":
        return OllamaLLM()
    if provider == "claude":
        return ClaudeLLM()
    raise ValueError(f"Unknown LLM provider '{provider}' (use 'ollama' or 'claude').")
