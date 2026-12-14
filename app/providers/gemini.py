"""Native Google Gemini REST API wire-format adapter."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.providers.base import (
    BaseProviderAdapter,
    ChatCompletionRequest,
    ProviderError,
    ProviderRateLimitError,
    ProviderUnavailableError,
    format_sse_chunk,
    make_completion_id,
    parse_retry_after,
    strip_foreign_thinking,
)

GEMINI_FINISH_REASON_MAP = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "OTHER": "stop",
}


class GeminiAdapter(BaseProviderAdapter):
    """Translates canonical OpenAI chat requests to/from native Gemini REST API."""

    def _build_headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.config.api_key or "",
        }

    def _build_payload(self, request: ChatCompletionRequest) -> dict[str, Any]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in request.messages:
            text = msg.text_content()
            if msg.role in ("system", "developer"):
                if text:
                    system_parts.append(text)
                continue

            gemini_role = "model" if msg.role == "assistant" else "user"
            if gemini_role == "model":
                text = strip_foreign_thinking(text)
            if not text:
                continue

            # Gemini expects alternating user/model turns; merge adjacent same-role turns.
            if contents and contents[-1]["role"] == gemini_role:
                contents[-1]["parts"].append({"text": text})
            else:
                contents.append({"role": gemini_role, "parts": [{"text": text}]})

        if not contents:
            contents.append({"role": "user", "parts": [{"text": ""}]})

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_parts)}]
            }

        gen_config: dict[str, Any] = {}
        if request.temperature is not None:
            gen_config["temperature"] = request.temperature
        if request.top_p is not None:
            gen_config["topP"] = request.top_p
        if request.effective_max_tokens is not None:
            gen_config["maxOutputTokens"] = request.effective_max_tokens
        if request.stop is not None:
            gen_config["stopSequences"] = (
                [request.stop] if isinstance(request.stop, str) else list(request.stop)
            )
        if gen_config:
            payload["generationConfig"] = gen_config

        return payload

    def _raise_for_status(self, response: httpx.Response, body_text: str) -> None:
        status = response.status_code
        snippet = body_text[:500].strip() or response.reason_phrase
        if status == 429:
            raise ProviderRateLimitError(
                self.name,
                f"gemini rate limited (429): {snippet}",
                retry_after=parse_retry_after(response.headers),
            )
        if status >= 500:
            raise ProviderUnavailableError(
                self.name,
                f"gemini upstream error ({status}): {snippet}",
                status_code=status,
            )
        if status >= 400:
            raise ProviderError(
                self.name,
                f"gemini request error ({status}): {snippet}",
                status_code=status,
                retryable=False,
            )

    @staticmethod
    def _extract_text_from_candidate(candidate: dict[str, Any]) -> str:
        """Extract visible response text while omitting Gemini thought parts."""
        content = candidate.get("content") or {}
        parts = content.get("parts") or []
        chunks: list[str] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("thought") is True:
                continue
            text = part.get("text")
            if isinstance(text, str):
                chunks.append(text)
        return "".join(chunks)

    @staticmethod
    def _map_finish_reason(raw_reason: str | None) -> str | None:
        if not raw_reason:
            return None
        return GEMINI_FINISH_REASON_MAP.get(raw_reason, "stop")

    async def complete(
        self,
        request: ChatCompletionRequest,
        *,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        target_model = model_override or self.config.model
        url = f"{self.config.base_url}/models/{target_model}:generateContent"
        payload = self._build_payload(request)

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
                f"gemini connection failure: {exc}",
            ) from exc

        if response.status_code >= 400:
            self._raise_for_status(response, response.text)

        data = response.json()
        candidates = data.get("candidates") or []
        candidate = candidates[0] if candidates else {}
        text = self._extract_text_from_candidate(candidate)
        finish_reason = self._map_finish_reason(candidate.get("finishReason")) or "stop"

        usage_meta = data.get("usageMetadata") or {}
        prompt_tokens = int(usage_meta.get("promptTokenCount", 0))
        completion_tokens = int(usage_meta.get("candidatesTokenCount", 0))
        total_tokens = int(
            usage_meta.get("totalTokenCount", prompt_tokens + completion_tokens)
        )

        return {
            "id": make_completion_id(),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": target_model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": text,
                    },
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
        }

    async def open_stream(
        self,
        request: ChatCompletionRequest,
        *,
        model_override: str | None = None,
    ) -> AsyncIterator[str]:
        target_model = model_override or self.config.model
        url = f"{self.config.base_url}/models/{target_model}:streamGenerateContent?alt=sse"
        payload = self._build_payload(request)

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
                f"gemini connection failure: {exc}",
            ) from exc

        if response.status_code >= 400:
            body = (await response.aread()).decode("utf-8", errors="replace")
            await response.aclose()
            self._raise_for_status(response, body)

        completion_id = make_completion_id()
        created = int(time.time())

        async def _iter_sse() -> AsyncIterator[str]:
            sent_role = False
            last_finish_reason: str | None = None
            try:
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw_json = line[5:].strip()
                    if not raw_json or raw_json == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(raw_json)
                    except json.JSONDecodeError:
                        continue

                    candidates = chunk.get("candidates") or []
                    if not candidates:
                        continue
                    candidate = candidates[0]
                    text = self._extract_text_from_candidate(candidate)
                    finish_reason = self._map_finish_reason(
                        candidate.get("finishReason")
                    )

                    if text:
                        delta: dict[str, Any] = {"content": text}
                        if not sent_role:
                            delta = {"role": "assistant", "content": text}
                            sent_role = True
                        yield format_sse_chunk(
                            completion_id,
                            target_model,
                            delta=delta,
                            finish_reason=None,
                            created=created,
                        )

                    if finish_reason:
                        last_finish_reason = finish_reason

                if not sent_role:
                    yield format_sse_chunk(
                        completion_id,
                        target_model,
                        delta={"role": "assistant", "content": ""},
                        finish_reason=None,
                        created=created,
                    )

                yield format_sse_chunk(
                    completion_id,
                    target_model,
                    delta={},
                    finish_reason=last_finish_reason or "stop",
                    created=created,
                )
                yield "data: [DONE]\n\n"
            finally:
                await response.aclose()

        return _iter_sse()
