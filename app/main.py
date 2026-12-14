"""FastAPI application entrypoint, lifespan management, and health diagnostics."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request

from app.api.chat import router as chat_router
from app.config import ProviderConfig, Settings, get_settings
from app.providers.base import BaseProviderAdapter
from app.providers.gemini import GeminiAdapter
from app.providers.groq import GroqAdapter
from app.providers.ollama import OllamaAdapter
from app.routing.quota_manager import QuotaManager


ADAPTER_CLASSES: dict[str, type[BaseProviderAdapter]] = {
    "ollama": OllamaAdapter,
    "gemini": GeminiAdapter,
    "groq": GroqAdapter,
}


def build_providers(
    configs: dict[str, ProviderConfig],
    client: httpx.AsyncClient,
) -> dict[str, BaseProviderAdapter]:
    """Instantiate adapters for every configured and enabled provider."""
    providers: dict[str, BaseProviderAdapter] = {}
    for name, cfg in configs.items():
        if not cfg.is_configured:
            continue
        adapter_cls = ADAPTER_CLASSES.get(name)
        if adapter_cls is not None:
            providers[name] = adapter_cls(cfg, client)
    return providers


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI proxy application."""
    resolved_settings = settings or get_settings()

    logging.basicConfig(
        level=getattr(logging, resolved_settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        limits = httpx.Limits(max_connections=100, max_keepalive_connections=20)
        client = httpx.AsyncClient(limits=limits)
        provider_configs = resolved_settings.get_provider_configs()
        active_configs = {
            name: cfg for name, cfg in provider_configs.items() if cfg.is_configured
        }

        application.state.settings = resolved_settings
        application.state.http_client = client
        application.state.providers = build_providers(active_configs, client)
        application.state.quota_manager = QuotaManager(
            active_configs,
            default_cooldown_seconds=resolved_settings.provider_cooldown_seconds,
        )
        try:
            yield
        finally:
            await client.aclose()

    application = FastAPI(
        title="Beherit — Hybrid Local-Cloud LLM Router",
        version="0.1.0",
        description=(
            "Drop-in OpenAI-compatible local proxy with streaming pass-through, "
            "429 circuit-breaker fallback, and privacy-scoped shared memory."
        ),
        lifespan=lifespan,
    )

    application.include_router(chat_router)

    @application.get("/health", tags=["system"])
    async def health(request: Request) -> dict[str, Any]:
        providers: dict[str, BaseProviderAdapter] = request.app.state.providers
        quota_manager: QuotaManager = request.app.state.quota_manager
        return {
            "status": "ok",
            "configured_providers": {
                name: adapter.model for name, adapter in providers.items()
            },
            "fallback_order": request.app.state.settings.get_fallback_order(),
            "quotas": quota_manager.get_status(),
        }

    return application


app = create_app()
