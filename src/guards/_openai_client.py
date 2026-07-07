"""Tiny OpenAI-compatible chat client shared by every guard baseline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

try:
    from openai import OpenAI  # type: ignore
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ChatResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    raw: dict[str, Any]


class OpenAIChatClient:
    """Thin wrapper. Local vLLM endpoints accept any api_key string."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "EMPTY",
        timeout: float = 60.0,
    ) -> None:
        if OpenAI is None:
            raise ImportError("openai package is required; pip install openai>=1.50.0")
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.base_url = base_url

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 256,
        seed: int = 42,
        extra: dict[str, Any] | None = None,
    ) -> ChatResult:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        if extra:
            payload.update(extra)
        # Bounded retry: shared vLLM endpoints under GPU contention throw transient
        # timeouts / 5xx that would otherwise become agent_errors and silently drop
        # a committee vote. Retry a few times with linear backoff before giving up;
        # the final failure still propagates so the caller's error path is intact.
        max_retries, backoff = 3, 1.5
        resp = None
        for attempt in range(max_retries):
            try:
                resp = self._client.chat.completions.create(**payload)
                break
            except Exception:
                if attempt == max_retries - 1:
                    raise
                time.sleep(backoff * (attempt + 1))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        usage = getattr(resp, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return ChatResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            raw={"finish_reason": getattr(choice, "finish_reason", None)},
        )
