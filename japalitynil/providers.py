"""LLM provider abstraction for Japalitynil.

The mock provider keeps examples/tests deterministic and offline. Real provider
implementations use only the Python standard library so JNL can call hosted
OpenAI-compatible APIs, Anthropic, or local Ollama without runtime dependencies.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from urllib.parse import unquote
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol


@dataclass
class LLMResponse:
    text: str
    confidence: float = 1.0
    meta: Dict[str, object] = field(default_factory=dict)


class LLMProvider(Protocol):
    """Minimal provider interface. Implementations must be deterministic or
    accept a seed, so JNL programs can be unit-tested."""

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        retry_hint: Optional[str] = None,
    ) -> LLMResponse: ...


class ProviderError(Exception):
    """Raised when a provider cannot be configured or returns an invalid result."""


# ---------------------------------------------------------------------------
# Mock provider
# ---------------------------------------------------------------------------


class MockLLMProvider:
    """Deterministic mock provider.

    It inspects the prompt for goal keywords and produces a canned reply that
    happens to satisfy the constraints in the bundled examples. When the
    executor supplies a `retry_hint` (verification failure reason), the mock
    uses it to adjust its output - simulating how a real LLM would incorporate
    feedback.
    """

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        retry_hint: Optional[str] = None,
    ) -> LLMResponse:
        p = prompt.lower()
        confidence = 0.9
        retry = (retry_hint or "").lower()

        # --- Greeting example -------------------------------------------------
        if "greet" in p and "one-line" in p:
            name = _extract_known(prompt, "name") or "friend"
            text = f"Hi {name}, nice to meet you!"
            return LLMResponse(text=text, confidence=0.95)

        # --- Customer reply example ------------------------------------------
        if "customer" in p and ("refund" in p or "complaint" in p or "reply" in p):
            msg = _extract_known(prompt, "customer_msg") or ""
            mentions_money = "money back" in msg.lower() or "refund" in msg.lower()

            # Respect retry feedback.
            avoid_dates = "date" in retry
            fewer_sorries = "apolog" in retry

            parts: List[str] = []
            if not fewer_sorries:
                parts.append("I'm sorry to hear about this")
            else:
                parts.append("I hear you")
            parts.append("I understand how frustrating this must feel")
            if mentions_money:
                parts.append(
                    "our refund_policy covers this situation and "
                    "we will process your refund as soon as we can"
                )
            else:
                parts.append("we will look into this right away")
            if not avoid_dates and "date" not in retry:
                # keep deliberately vague - no concrete dates
                parts.append("I appreciate your patience")
            text = ". ".join(parts) + "."
            return LLMResponse(text=text, confidence=0.9)

        # --- Fallback ---------------------------------------------------------
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
        return LLMResponse(
            text=f"[mock:{digest}] " + prompt.splitlines()[0][:80],
            confidence=confidence,
        )


# ---------------------------------------------------------------------------
# Real providers
# ---------------------------------------------------------------------------


class OpenAICompatibleProvider:
    """Provider for OpenAI chat-completions compatible APIs.

    Works with OpenAI and many local/proxy servers that expose
    `/chat/completions` under an OpenAI-compatible base URL.
    """

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        require_api_key: bool = True,
        timeout: float = 60.0,
    ) -> None:
        if require_api_key and not api_key:
            raise ProviderError(
                "OpenAI-compatible provider requires an API key "
                "(pass --api-key or set the configured env var)"
            )
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        retry_hint: Optional[str] = None,
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Execute the Japalitynil LLM step. Return only the "
                        "requested output, with no markdown wrapper."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = _json_post(
            f"{self.base_url}/chat/completions",
            headers,
            payload,
            self.timeout,
        )
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError("OpenAI-compatible response missing text") from e
        return LLMResponse(
            text=str(text).strip(),
            confidence=_coerce_confidence(data),
            meta={"provider": "openai-compatible", "model": self.model},
        )


class AnthropicProvider:
    """Provider for Anthropic Messages API."""

    def __init__(
        self,
        *,
        model: str = "claude-3-5-haiku-latest",
        api_key: Optional[str] = None,
        base_url: str = "https://api.anthropic.com",
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ProviderError(
                "Anthropic provider requires an API key "
                "(pass --api-key or set the configured env var)"
            )
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        retry_hint: Optional[str] = None,
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "system": (
                "Execute the Japalitynil LLM step. Return only the requested "
                "output, with no markdown wrapper."
            ),
            "messages": [{"role": "user", "content": prompt}],
        }
        data = _json_post(
            f"{self.base_url}/v1/messages",
            {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            payload,
            self.timeout,
        )
        try:
            parts = data["content"]
            text = "".join(
                str(part.get("text", "")) for part in parts
                if part.get("type") == "text"
            )
        except (KeyError, TypeError) as e:
            raise ProviderError("Anthropic response missing text") from e
        if not text:
            raise ProviderError("Anthropic response contained no text")
        return LLMResponse(
            text=text.strip(),
            confidence=_coerce_confidence(data),
            meta={"provider": "anthropic", "model": self.model},
        )


class OllamaProvider:
    """Provider for local Ollama `/api/generate`."""

    def __init__(
        self,
        *,
        model: str = "llama3.1",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        retry_hint: Optional[str] = None,
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0.2},
        }
        data = _json_post(
            f"{self.base_url}/api/generate",
            {"Content-Type": "application/json"},
            payload,
            self.timeout,
        )
        try:
            text = data["response"]
        except (KeyError, TypeError) as e:
            raise ProviderError("Ollama response missing text") from e
        return LLMResponse(
            text=str(text).strip(),
            confidence=_coerce_confidence(data),
            meta={"provider": "ollama", "model": self.model},
        )


class SelfConsistencyProvider:
    """Sample a provider multiple times and return the most common answer.

    This is a lightweight confidence estimator: agreement among samples raises
    confidence, disagreement exposes uncertainty in `meta["samples"]`.
    """

    def __init__(self, base: LLMProvider, *, samples: int = 3) -> None:
        if samples < 1:
            raise ProviderError("self-consistency samples must be >= 1")
        self.base = base
        self.samples = samples

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        retry_hint: Optional[str] = None,
    ) -> LLMResponse:
        responses = [
            self.base.complete(
                prompt, max_tokens=max_tokens, retry_hint=retry_hint
            )
            for _ in range(self.samples)
        ]
        buckets: Dict[str, List[LLMResponse]] = {}
        for response in responses:
            buckets.setdefault(_normalize_answer(response.text), []).append(response)
        winner_key, winner_group = max(
            buckets.items(), key=lambda item: (len(item[1]), item[1][0].confidence)
        )
        chosen = winner_group[0]
        agreement = len(winner_group) / self.samples
        confidence = min(chosen.confidence, agreement)
        return LLMResponse(
            text=chosen.text,
            confidence=confidence,
            meta={
                **chosen.meta,
                "self_consistency_samples": self.samples,
                "self_consistency_agreement": agreement,
                "samples": [r.text for r in responses],
                "winner": winner_key,
            },
        )


def provider_from_config(
    provider: str,
    *,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    api_key_env: Optional[str] = None,
    base_url: Optional[str] = None,
    consistency: int = 1,
) -> LLMProvider:
    """Build a provider from CLI-friendly options."""

    name = provider.lower().strip()
    if name == "mock":
        built: LLMProvider = MockLLMProvider()
    elif name == "openai":
        key = api_key or os.environ.get(api_key_env or "OPENAI_API_KEY")
        built = OpenAICompatibleProvider(
            model=model or "gpt-4o-mini",
            api_key=key,
            base_url=base_url or "https://api.openai.com/v1",
        )
    elif name == "openai-compatible":
        env_key = os.environ.get(api_key_env) if api_key_env else None
        built = OpenAICompatibleProvider(
            model=model or "gpt-4o-mini",
            api_key=api_key or env_key,
            base_url=base_url or "http://localhost:8000/v1",
            require_api_key=False,
        )
    elif name == "anthropic":
        key = api_key or os.environ.get(api_key_env or "ANTHROPIC_API_KEY")
        built = AnthropicProvider(
            model=model or "claude-3-5-haiku-latest",
            api_key=key,
            base_url=base_url or "https://api.anthropic.com",
        )
    elif name == "ollama":
        built = OllamaProvider(
            model=model or "llama3.1",
            base_url=base_url or "http://localhost:11434",
        )
    else:
        raise ProviderError(f"unknown provider: {provider!r}")

    if consistency > 1:
        return SelfConsistencyProvider(built, samples=consistency)
    if consistency < 1:
        raise ProviderError("--consistency must be >= 1")
    return built


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_known(prompt: str, var: str) -> Optional[str]:
    """Pull the value of a `known` binding out of our structured prompt."""
    m = re.search(rf"- {re.escape(var)}: (.+?)(?:\n|$)", prompt)
    if m:
        return m.group(1).strip()
    m = re.search(rf"^B\|{re.escape(var)}\|(.+?)(?:\n|$)", prompt, re.MULTILINE)
    if m:
        return unquote(m.group(1).strip())
    return None


def _json_post(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, object],
    timeout: float,
) -> Dict[str, object]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise ProviderError(f"provider HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise ProviderError(f"provider request failed: {e.reason}") from e

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ProviderError("provider returned invalid JSON") from e
    if not isinstance(data, dict):
        raise ProviderError("provider returned a non-object JSON response")
    return data


def _coerce_confidence(data: Dict[str, object]) -> float:
    value = data.get("confidence")
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    return 1.0


def _normalize_answer(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())
