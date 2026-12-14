"""Groq free-tier OpenAI-compatible provider adapter."""

from __future__ import annotations

from app.providers.ollama import OpenAICompatibleAdapter


class GroqAdapter(OpenAICompatibleAdapter):
    """Adapter for Groq's OpenAI-compatible `/openai/v1/chat/completions` API.

    Inherits request serialization, foreign thinking-block sanitization,
    pre-first-token 429/5xx error handling, and SSE streaming pass-through from
    `OpenAICompatibleAdapter`.
    """
