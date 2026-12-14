"""Canonical message schema, error types, and base provider adapter interface."""

from __future__ import annotations

import json
import re
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.config import ProviderConfig


THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL | re.IGNORECASE)


class CanonicalMessage(BaseModel):
    """Provider-agnostic chat message stored and routed across providers."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None

    def text_content(self) -> str:
        """Flatten string or multimodal content parts into plain text."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts: list[str] = []
        for item in self.content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)

    def to_clean_openai_dict(self, strip_thinking: bool = True) -> dict[str, Any]:
        """Serialize to OpenAI wire format while stripping foreign thinking fields."""
        role = "system" if self.role == "developer" else self.role
        payload: dict[str, Any] = {"role": role}

        if isinstance(self.content, str):
            content = (
                strip_foreign_thinking(self.content)
                if strip_thinking and role == "assistant"
                else self.content
            )
            payload["content"] = content
        elif self.content is not None:
            payload["content"] = self.content
        else:
            payload["content"] = ""

        if self.name:
            payload["name"] = self.name
        if self.tool_call_id:
            payload["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            payload["tool_calls"] = self.tool_calls

        # Deliberately omit foreign reasoning_content / thinking_blocks extras
        return payload


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible `/v1/chat/completions` request schema."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(default="auto")
    messages: list[CanonicalMessage]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    stop: str | list[str] | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    user: str | None = None

    @property
    def effective_max_tokens(self) -> int | None:
        return self.max_completion_tokens or self.max_tokens


class ProviderError(Exception):
    """Base error raised by upstream provider adapters."""

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        status_code: int = 502,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after


class ProviderRateLimitError(ProviderError):
    """Raised when an upstream provider responds with HTTP 429."""

    def __init__(
        self,
        provider: str,
        message: str = "Rate limit exceeded",
        *,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(
            provider=provider,
            message=message,
            status_code=429,
            retryable=True,
            retry_after=retry_after,
        )


class ProviderUnavailableError(ProviderError):
    """Raised on upstream 5xx, network failures, or connection timeouts."""

    def __init__(
        self,
        provider: str,
        message: str = "Provider unavailable",
        *,
        status_code: int = 503,
    ) -> None:
        super().__init__(
            provider=provider,
            message=message,
            status_code=status_code,
            retryable=True,
        )


def strip_foreign_thinking(text: str) -> str:
    """Remove inline `<think>...</think>` blocks from prior assistant messages."""
    return THINK_TAG_RE.sub("", text).strip()


def parse_retry_after(headers: httpx.Headers) -> float | None:
    """Parse numeric `Retry-After` HTTP header seconds if present."""
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        value = float(raw)
        return value if value > 0 else None
    except ValueError:
        return None


def make_completion_id() -> str:
    """Generate an OpenAI-style chat completion identifier."""
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def format_sse_chunk(
    completion_id: str,
    model: str,
    *,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    created: int | None = None,
) -> str:
    """Format a single OpenAI-compatible SSE chunk frame."""
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created or int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


class BaseProviderAdapter(ABC):
    """Abstract interface implemented by every local and cloud LLM adapter."""

    def __init__(self, config: ProviderConfig, client: httpx.AsyncClient) -> None:
        self.config = config
        self.client = client

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def model(self) -> str:
        return self.config.model

    @abstractmethod
    async def complete(
        self,
        request: ChatCompletionRequest,
        *,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        """Execute a non-streaming completion and return an OpenAI JSON dict."""

    @abstractmethod
    async def open_stream(
        self,
        request: ChatCompletionRequest,
        *,
        model_override: str | None = None,
    ) -> AsyncIterator[str]:
        """Validate upstream connection and return an async SSE frame iterator.

        Implementations MUST check HTTP status codes (raising
        `ProviderRateLimitError` / `ProviderUnavailableError` on 429/5xx)
        before returning the iterator so the proxy can fall back cleanly before
        streaming the first token to the client.
        """
