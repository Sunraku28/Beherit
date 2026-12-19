"""OpenAI-compatible `/v1/chat/completions` and `/v1/models` endpoints."""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.providers.base import (
    BaseProviderAdapter,
    ChatCompletionRequest,
    ProviderError,
    ProviderRateLimitError,
    ProviderUnavailableError,
)
from app.routing.quota_manager import QuotaManager
from app.routing.router import HybridRouter, RoutingDecision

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


def _build_router_headers(
    *,
    decision: RoutingDecision,
    provider_name: str,
    model_used: str,
    fallback_triggered: bool,
    total_latency_ms: float,
    session_id: str | None,
    streaming: bool,
) -> dict[str, str]:
    """Build standard debug and telemetry response headers."""
    complexity_str = (
        f"{decision.complexity_score:.4f}"
        if decision.complexity_score is not None
        else "skipped"
    )
    headers = {
        "X-Router-Provider": provider_name,
        "X-Router-Model": model_used,
        "X-Router-Fallback": str(fallback_triggered).lower(),
        "X-Router-Complexity": complexity_str,
        "X-Router-Sensitivity": decision.sensitivity,
        "X-Router-Stage": decision.stage,
        "X-Router-Reason": decision.reason,
        "X-Router-Overhead-Ms": f"{decision.routing_latency_ms:.2f}",
        "X-Router-Latency-Ms": f"{total_latency_ms:.2f}",
    }
    if streaming:
        headers["Cache-Control"] = "no-cache"
        headers["X-Accel-Buffering"] = "no"
    if session_id:
        headers["X-Session-Id"] = session_id
    return headers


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
    """Drop-in OpenAI `/v1/chat/completions` proxy with 2-stage routing and fallback."""
    started_at = time.perf_counter()
    providers: dict[str, BaseProviderAdapter] = request.app.state.providers
    quota_manager: QuotaManager = request.app.state.quota_manager
    hybrid_router: HybridRouter = request.app.state.router

    if not providers:
        return _openai_error(
            503,
            "No LLM providers are configured. Check your .env settings.",
            "service_unavailable",
        )

    decision = await hybrid_router.route(
        payload,
        preferred_provider=x_preferred_provider,
    )

    if not decision.candidates:
        if decision.privacy_locked:
            return _openai_error(
                503,
                "Sensitive content detected (local_only), but no local provider is configured. "
                "Cloud routing is strictly blocked.",
                "privacy_local_unavailable",
            )
        return _openai_error(
            503,
            "No eligible providers available for this request.",
            "service_unavailable",
        )

    errors: list[str] = []
    fallback_triggered = False

    for idx, (provider_name, model_override) in enumerate(decision.candidates):
        adapter = providers[provider_name]

        # Defense-in-depth privacy guard: never dispatch a local_only turn to cloud
        if decision.privacy_locked and adapter.config.kind != "local":
            logger.error(
                "Blocked attempted cloud dispatch to %s for local_only request.",
                provider_name,
            )
            continue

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
                headers = _build_router_headers(
                    decision=decision,
                    provider_name=provider_name,
                    model_used=used_model,
                    fallback_triggered=fallback_triggered,
                    total_latency_ms=latency_ms,
                    session_id=x_session_id,
                    streaming=True,
                )
                return StreamingResponse(
                    stream_iter,
                    media_type="text/event-stream",
                    headers=headers,
                )

            result = await adapter.complete(payload, model_override=model_override)
            quota_manager.record_success(provider_name)
            latency_ms = (time.perf_counter() - started_at) * 1000.0
            headers = _build_router_headers(
                decision=decision,
                provider_name=provider_name,
                model_used=used_model,
                fallback_triggered=fallback_triggered,
                total_latency_ms=latency_ms,
                session_id=x_session_id,
                streaming=False,
            )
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
            logger.error("Non-retryable error from %s: %s", provider_name, exc.message)
            return _openai_error(exc.status_code, exc.message, "invalid_request_error")

    if decision.privacy_locked:
        return _openai_error(
            503,
            "Sensitive content detected (local_only) and local provider failed; "
            "cloud fallback is blocked: " + "; ".join(errors),
            "privacy_local_unavailable",
        )

    return _openai_error(
        503,
        "All candidate providers failed or are in cooldown: " + "; ".join(errors),
        "service_unavailable",
    )
