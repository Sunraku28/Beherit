"""Phase 1 end-to-end verification tests for proxy, streaming, fallback, and OpenAI SDK."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI

from app.config import Settings
from app.main import create_app
from app.providers.base import CanonicalMessage, strip_foreign_thinking
from app.routing.quota_manager import QuotaManager


class FakeClock:
    """Deterministic monotonic clock for testing circuit-breaker cooldowns."""

    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_settings() -> Settings:
    return Settings(
        OLLAMA_BASE_URL="http://ollama.local/v1",
        OLLAMA_MODEL="qwen2.5-coder:7b",
        GOOGLE_API_KEY="test-gemini-key",
        GEMINI_BASE_URL="https://gemini.local/v1beta",
        GEMINI_MODEL="gemini-2.5-flash",
        GROQ_API_KEY=None,
        DEFAULT_FALLBACK_ORDER="gemini,ollama",
        PROVIDER_COOLDOWN_SECONDS=30.0,
    )


def _attach_mock_transport(app, handler) -> None:
    """Replace the shared httpx client on app.state with a MockTransport client."""
    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.http_client = mock_client
    for adapter in app.state.providers.values():
        adapter.client = mock_client


def test_strip_foreign_thinking_blocks() -> None:
    raw = "<think>internal chain of thought</think>\nFinal clean answer."
    assert strip_foreign_thinking(raw) == "Final clean answer."

    msg = CanonicalMessage(
        role="assistant",
        content=raw,
        reasoning_content="should be stripped",
        thinking_blocks=[{"type": "thinking", "thinking": "secret"}],
    )
    cleaned = msg.to_clean_openai_dict(strip_thinking=True)
    assert cleaned == {"role": "assistant", "content": "Final clean answer."}
    assert "reasoning_content" not in cleaned
    assert "thinking_blocks" not in cleaned


def test_quota_manager_cooldown_and_recovery() -> None:
    clock = FakeClock()
    settings = _make_settings()
    qm = QuotaManager(
        settings.get_provider_configs(),
        default_cooldown_seconds=30.0,
        clock=clock,
    )

    assert qm.try_acquire("gemini") is True
    cooldown = qm.mark_rate_limited("gemini", retry_after=10.0)
    assert cooldown == 10.0
    assert qm.is_available("gemini") is False
    assert qm.try_acquire("gemini") is False

    clock.advance(10.1)
    assert qm.is_available("gemini") is True
    assert qm.try_acquire("gemini") is True
    qm.record_success("gemini")
    assert qm.get_status()["gemini"]["consecutive_failures"] == 0


@pytest.mark.asyncio
async def test_gemini_wire_translation_and_429_fallback_to_ollama() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "gemini.local" in str(request.url):
            # First call succeeds; second call simulates 429 rate limit
            if len([c for c in calls if "gemini.local" in c]) == 1:
                body = json.loads(request.content.decode())
                assert body["systemInstruction"]["parts"][0]["text"] == "Be concise."
                assert body["contents"][0]["role"] == "user"
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [
                                        {"thought": True, "text": "hidden thought"},
                                        {"text": "Hello from Gemini!"},
                                    ],
                                },
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 5,
                            "candidatesTokenCount": 4,
                            "totalTokenCount": 9,
                        },
                    },
                )
            return httpx.Response(
                429,
                headers={"Retry-After": "45"},
                json={"error": {"message": "Quota exceeded"}},
            )

        # Fallback hits local Ollama
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-ollama-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "qwen2.5-coder:7b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello from Ollama!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
            },
        )

    app = create_app(_make_settings(), load_classifier=False)
    async with app.router.lifespan_context(app):
        _attach_mock_transport(app, handler)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Gemini succeeds and strips internal thought part
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini",
                    "messages": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "Hi"},
                    ],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-Router-Provider"] == "gemini"
            assert r1.headers["X-Router-Fallback"] == "false"
            assert r1.json()["choices"][0]["message"]["content"] == "Hello from Gemini!"

            # 2. Gemini returns 429 -> seamless fallback to Ollama
            r2 = await client.post(
                "/v1/chat/completions",
                json={"model": "gemini", "messages": [{"role": "user", "content": "Hi again"}]},
            )
            assert r2.status_code == 200
            assert r2.headers["X-Router-Provider"] == "ollama"
            assert r2.headers["X-Router-Fallback"] == "true"
            assert r2.json()["choices"][0]["message"]["content"] == "Hello from Ollama!"

            # 3. Subsequent request skips Gemini immediately (circuit breaker open)
            gemini_calls_before = len([c for c in calls if "gemini.local" in c])
            r3 = await client.post(
                "/v1/chat/completions",
                json={"model": "gemini", "messages": [{"role": "user", "content": "Third"}]},
            )
            assert r3.status_code == 200
            assert r3.headers["X-Router-Provider"] == "ollama"
            gemini_calls_after = len([c for c in calls if "gemini.local" in c])
            assert gemini_calls_after == gemini_calls_before


@pytest.mark.asyncio
async def test_streaming_pre_first_token_429_fallback_with_openai_sdk() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "gemini.local" in str(request.url):
            return httpx.Response(429, json={"error": {"message": "Too many requests"}})

        sse_body = (
            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,'
            '"model":"qwen2.5-coder:7b","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello "},"finish_reason":null}]}\n\n'
            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,'
            '"model":"qwen2.5-coder:7b","choices":[{"index":0,"delta":{"content":"stream!"},"finish_reason":null}]}\n\n'
            'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,'
            '"model":"qwen2.5-coder:7b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    app = create_app(_make_settings(), load_classifier=False)
    async with app.router.lifespan_context(app):
        _attach_mock_transport(app, handler)
        asgi_http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test/v1",
        )
        sdk_client = AsyncOpenAI(
            api_key="local-dummy-key",
            base_url="http://test/v1",
            http_client=asgi_http,
        )
        try:
            stream = await sdk_client.chat.completions.create(
                model="gemini",
                messages=[{"role": "user", "content": "Say hello"}],
                stream=True,
            )
            collected: list[str] = []
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    collected.append(delta)
            assert "".join(collected) == "Hello stream!"
        finally:
            await asgi_http.aclose()


@pytest.mark.asyncio
async def test_gemini_sse_streaming_translation_with_openai_sdk() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "streamGenerateContent?alt=sse" in str(request.url)
        sse_body = (
            'data: {"candidates":[{"content":{"role":"model","parts":[{"thought":true,"text":"plan"},{"text":"Hi "}]}}]}\n\n'
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"there!"}]},"finishReason":"STOP"}]}\n\n'
        )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    app = create_app(_make_settings(), load_classifier=False)
    async with app.router.lifespan_context(app):
        _attach_mock_transport(app, handler)
        asgi_http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test/v1",
        )
        sdk_client = AsyncOpenAI(
            api_key="local-dummy-key",
            base_url="http://test/v1",
            http_client=asgi_http,
        )
        try:
            stream = await sdk_client.chat.completions.create(
                model="gemini",
                messages=[{"role": "user", "content": "Greet me"}],
                stream=True,
            )
            collected: list[str] = []
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    collected.append(delta)
            assert "".join(collected) == "Hi there!"
        finally:
            await asgi_http.aclose()
