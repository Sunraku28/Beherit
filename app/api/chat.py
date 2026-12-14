"""OpenAI-compatible `/v1/chat/completions` and `/v1/models` endpoints."""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import Settings
from app.providers.base import (
    BaseProviderAdapter,
    ChatCompletionRequest,
    ProviderError,
    ProviderRateLimitError,
    ProviderUnavailableError,
)
from app.routing.quota_manager import QuotaManager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["openai-compatible"])


def _openai_error(status_code: int, message: str, error_type: str) -> JSONResponse:
    """Return an OpenAI-compatible JSON error envelope."""
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": status_code,
            }
        },
    )


def _resolve_candidates(
    requested_model: str,
    preferred_provider: str | None,
    providers: dict[str, BaseProviderAdapter],
    fallback_order: list[str],
) -> list[tuple[str, str | None]]:
    """Build an ordered list of `(provider_name, model_override)` candidates."""
    candidates: list[tuple[str, str | None]] = []
    seen: set[str] = set()

    def _add(name: str, model_override: str | None = None) -> None:
        if name in providers and name not in seen:
            candidates.append((name, model_override))
            seen.add(name)

    # 1. Explicit header override (useful for testing & client pinning)
    if preferred_provider:
        _add(preferred_provider.strip().lower())

    # 2. Model-based targeting ("provider/model", provider name, or exact configured model)
    raw_model = requested_model.strip()
    lower_model = raw_model.lower()
    if lower_model and lower_model != "auto":
        if "/" in raw_model:
            prefix, sub_model = raw_model.split("/", 1)
            prefix_lower = prefix.lower()
            if prefix_lower in providers and sub_model:
                _add(prefix_lower, sub_model)
        elif lower_model in providers:
            _add(lower_model)
        else:
            for name, adapter in providers.items():
                if adapter.model.lower() == lower_model:
                    _add(name, raw_model)
                    break

    # 3. Default configured fallback chain
    for name in fallback_order:
        _add(name)

    # 4. Any remaining configured adapters not explicitly listed in fallback_order
    for name in providers:
        _add(name)

    return candidates


@router.get("/models")
async def list_models(request: Request) -> dict[str, Any]:
    """Return OpenAI-compatible list of available router & provider models."""
    providers: dict[str, BaseProviderAdapter] = request.app.state.providers
    now = int(time.time())
    models: list[dict[str, Any]] = [
        {
            "id": "auto",
            "object": "model",
            "created": now,
            "owned_by": "beherit-router",
        }
    ]
    for name, adapter in providers.items():
        models.append(
            {
                "id": f"{name}/{adapter.model}",
                "object": "model",
                "created": now,
                "owned_by": name,
            }
        )
    return {"object": "list", "data": models}


@router.post("/chat/completions")
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
    x_preferred_provider: str | None = Header(
        default=None, alias="X-Preferred-Provider"
    ),
):
    """Drop-in OpenAI `/v1/chat/completions` proxy with streaming and 429 fallback."""
    started_at = time.perf_counter()
    settings: Settings = request.app.state.settings
    providers: dict[str, BaseProviderAdapter] = request.app.state.providers
    quota_manager: QuotaManager = request.app.state.quota_manager

    if not providers:
        return _openai_error(
            503,
            "No LLM providers are configured. Check your .env settings.",
            "service_unavailable",
        )

    candidates = _resolve_candidates(
        requested_model=payload.model,
        preferred_provider=x_preferred_provider,
        providers=providers,
        fallback_order=settings.get_fallback_order(),
    )

    errors: list[str] = []
    fallback_triggered = False

    for idx, (provider_name, model_override) in enumerate(candidates):
        adapter = providers[provider_name]
        if not quota_manager.try_acquire(provider_name):
            remaining = quota_manager.cooldown_remaining(provider_name)
            reason = (
                f"{provider_name} in cooldown ({remaining:.1f}s remaining)"
                if remaining > 0
                else f"{provider_name} local RPM quota exhausted"
            )
            logger.info("Skipping provider %s: %s", provider_name, reason)
            errors.append(reason)
            fallback_triggered = True
            continue

        used_model = model_override or adapter.model
        if idx > 0:
            fallback_triggered = True

        try:
            if payload.stream:
                stream_iter = await adapter.open_stream(
                    payload, model_override=model_override
                )
                quota_manager.record_success(provider_name)
                latency_ms = (time.perf_counter() - started_at) * 1000.0
                headers = {
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-Router-Provider": provider_name,
                    "X-Router-Model": used_model,
                    "X-Router-Fallback": str(fallback_triggered).lower(),
                    "X-Router-Complexity": "n/a",
                    "X-Router-Sensitivity": "unclassified",
                    "X-Router-Latency-Ms": f"{latency_ms:.2f}",
                }
                if x_session_id:
                    headers["X-Session-Id"] = x_session_id
                return StreamingResponse(
                    stream_iter,
                    media_type="text/event-stream",
                    headers=headers,
                )

            result = await adapter.complete(payload, model_override=model_override)
            quota_manager.record_success(provider_name)
            latency_ms = (time.perf_counter() - started_at) * 1000.0
            headers = {
                "X-Router-Provider": provider_name,
                "X-Router-Model": used_model,
                "X-Router-Fallback": str(fallback_triggered).lower(),
                "X-Router-Complexity": "n/a",
                "X-Router-Sensitivity": "unclassified",
                "X-Router-Latency-Ms": f"{latency_ms:.2f}",
            }
            if x_session_id:
                headers["X-Session-Id"] = x_session_id
            return JSONResponse(content=result, headers=headers)

        except ProviderRateLimitError as exc:
            cooldown = quota_manager.mark_rate_limited(
                provider_name,
                retry_after=exc.retry_after,
                reason=exc.message,
            )
            logger.warning(
                "Provider %s hit 429; entering %.1fs cooldown and falling back.",
                provider_name,
                cooldown,
            )
            errors.append(exc.message)
            fallback_triggered = True
            continue

        except ProviderUnavailableError as exc:
            cooldown = quota_manager.mark_unavailable(
                provider_name, reason=exc.message
            )
            logger.warning(
                "Provider %s unavailable (%s); entering %.1fs cooldown and falling back.",
                provider_name,
                exc.message,
                cooldown,
            )
            errors.append(exc.message)
            fallback_triggered = True
            continue

        except ProviderError as exc:
            # Non-retryable 4xx client error from upstream; surface directly.
            logger.error("Non-retryable error from %s: %s", provider_name, exc.message)
            return _openai_error(exc.status_code, exc.message, "invalid_request_error")

    return _openai_error(
        503,
        "All candidate providers failed or are in cooldown: " + "; ".join(errors),
        "service_unavailable",
    )
