"""Local Ollama / OpenAI-compatible HTTPX provider adapter."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.providers.base import (
    BaseProviderAdapter,
    ChatCompletionRequest,
    ProviderError,
    ProviderRateLimitError,
    ProviderUnavailableError,
    parse_retry_after,
)


class OpenAICompatibleAdapter(BaseProviderAdapter):
    """Reusable adapter for OpenAI-compatible `/chat/completions` backends."""

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _build_payload(
        self,
        request: ChatCompletionRequest,
        *,
        model_override: str | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_override or self.config.model,
            "messages": [
                msg.to_clean_openai_dict(strip_thinking=True)
                for msg in request.messages
            ],
            "stream": stream,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.effective_max_tokens is not None:
            payload["max_tokens"] = request.effective_max_tokens
        if request.stop is not None:
            payload["stop"] = request.stop
        if request.presence_penalty is not None:
            payload["presence_penalty"] = request.presence_penalty
        if request.frequency_penalty is not None:
            payload["frequency_penalty"] = request.frequency_penalty
        if request.user is not None:
            payload["user"] = request.user
        return payload

    def _raise_for_status(self, response: httpx.Response, body_text: str) -> None:
        status = response.status_code
        snippet = body_text[:500].strip() or response.reason_phrase
        if status == 429:
            raise ProviderRateLimitError(
                self.name,
                f"{self.name} rate limited (429): {snippet}",
                retry_after=parse_retry_after(response.headers),
            )
        if status >= 500:
            raise ProviderUnavailableError(
                self.name,
                f"{self.name} upstream error ({status}): {snippet}",
                status_code=status,
            )
        if status >= 400:
            raise ProviderError(
                self.name,
                f"{self.name} request error ({status}): {snippet}",
                status_code=status,
                retryable=False,
            )

    async def complete(
        self,
        request: ChatCompletionRequest,
        *,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        url = f"{self.config.base_url}/chat/completions"
        payload = self._build_payload(
            request, model_override=model_override, stream=False
        )
        try:
            response = await self.client.post(
                url,
                headers=self._build_headers(),
                json=payload,
                timeout=self.config.timeout_seconds,
            )
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
            raise ProviderUnavailableError(
                self.name,
                f"{self.name} connection failure: {exc}",
            ) from exc

        if response.status_code >= 400:
            self._raise_for_status(response, response.text)

        return response.json()

    async def open_stream(
        self,
        request: ChatCompletionRequest,
        *,
        model_override: str | None = None,
    ) -> AsyncIterator[str]:
        url = f"{self.config.base_url}/chat/completions"
        payload = self._build_payload(
            request, model_override=model_override, stream=True
        )
        http_req = self.client.build_request(
            "POST",
            url,
            headers=self._build_headers(),
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        try:
            response = await self.client.send(http_req, stream=True)
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
            raise ProviderUnavailableError(
                self.name,
                f"{self.name} connection failure: {exc}",
            ) from exc

        if response.status_code >= 400:
            body = (await response.aread()).decode("utf-8", errors="replace")
            await response.aclose()
            self._raise_for_status(response, body)

        async def _iter_sse() -> AsyncIterator[str]:
            saw_done = False
            try:
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data:"):
                        data_val = line[5:].strip()
                        if data_val == "[DONE]":
                            saw_done = True
                            yield "data: [DONE]\n\n"
                            break
                        yield f"data: {data_val}\n\n"
                if not saw_done:
                    yield "data: [DONE]\n\n"
            finally:
                await response.aclose()

        return _iter_sse()


class OllamaAdapter(OpenAICompatibleAdapter):
    """Local Ollama / llama.cpp OpenAI-compatible runtime adapter."""
