"""Pydantic settings and provider registry configuration."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ProviderKind = Literal["local", "cloud"]


class ProviderConfig(BaseModel):
    """Static runtime configuration for a single LLM provider backend."""

    name: str
    kind: ProviderKind
    base_url: str
    model: str
    max_context: int
    api_key: str | None = None
    rpm_limit: int = 60
    timeout_seconds: float = 60.0
    enabled: bool = True

    @property
    def is_configured(self) -> bool:
        """Return True if the provider is enabled and has required credentials."""
        if not self.enabled:
            return False
        if self.kind == "cloud" and not self.api_key:
            return False
        return True


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Local LLM Runtime (Ollama / llama.cpp OpenAI-compatible endpoint)
    ollama_base_url: str = Field(
        default="http://localhost:11434/v1", alias="OLLAMA_BASE_URL"
    )
    ollama_model: str = Field(default="qwen2.5-coder:7b", alias="OLLAMA_MODEL")
    ollama_max_context: int = Field(default=8192, alias="OLLAMA_MAX_CONTEXT")
    ollama_timeout_seconds: float = Field(default=120.0, alias="OLLAMA_TIMEOUT_SECONDS")

    # Cloud Provider: Groq
    groq_api_key: str | None = Field(default=None, alias="GROQ_API_KEY")
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1", alias="GROQ_BASE_URL"
    )
    groq_model: str = Field(default="llama-3.3-70b-versatile", alias="GROQ_MODEL")
    groq_max_context: int = Field(default=128000, alias="GROQ_MAX_CONTEXT")
    groq_rpm_limit: int = Field(default=30, alias="GROQ_RPM_LIMIT")

    # Cloud Provider: Google Gemini
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta",
        alias="GEMINI_BASE_URL",
    )
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    gemini_max_context: int = Field(default=1048576, alias="GEMINI_MAX_CONTEXT")
    gemini_rpm_limit: int = Field(default=15, alias="GEMINI_RPM_LIMIT")

    # Database (used in Phase 3)
    database_url: str = Field(
        default="postgresql://router:router@localhost:5432/hybrid_router",
        alias="DATABASE_URL",
    )

    # Routing & Resilience Thresholds
    complexity_model_id: str = Field(
        default="Tamarillo/prompt-complexity-router-tiny-en",
        alias="COMPLEXITY_MODEL_ID",
    )
    embedding_model_id: str = Field(
        default="BAAI/bge-small-en-v1.5",
        alias="EMBEDDING_MODEL_ID",
    )
    complexity_threshold: float = Field(default=0.55, alias="COMPLEXITY_THRESHOLD")
    hysteresis_tau_up: float = Field(default=0.70, alias="HYSTERESIS_TAU_UP")
    provider_cooldown_seconds: float = Field(
        default=60.0, alias="PROVIDER_COOLDOWN_SECONDS"
    )
    default_fallback_order: str = Field(
        default="ollama,gemini,groq",
        alias="DEFAULT_FALLBACK_ORDER",
    )

    def get_provider_configs(self) -> dict[str, ProviderConfig]:
        """Build the provider registry keyed by canonical provider name."""
        return {
            "ollama": ProviderConfig(
                name="ollama",
                kind="local",
                base_url=self.ollama_base_url.rstrip("/"),
                model=self.ollama_model,
                max_context=self.ollama_max_context,
                rpm_limit=600,
                timeout_seconds=self.ollama_timeout_seconds,
                enabled=True,
            ),
            "gemini": ProviderConfig(
                name="gemini",
                kind="cloud",
                base_url=self.gemini_base_url.rstrip("/"),
                model=self.gemini_model,
                max_context=self.gemini_max_context,
                api_key=self.google_api_key,
                rpm_limit=self.gemini_rpm_limit,
                timeout_seconds=60.0,
                enabled=bool(self.google_api_key),
            ),
            "groq": ProviderConfig(
                name="groq",
                kind="cloud",
                base_url=self.groq_base_url.rstrip("/"),
                model=self.groq_model,
                max_context=self.groq_max_context,
                api_key=self.groq_api_key,
                rpm_limit=self.groq_rpm_limit,
                timeout_seconds=60.0,
                enabled=bool(self.groq_api_key),
            ),
        }

    def get_fallback_order(self) -> list[str]:
        """Return the ordered provider fallback chain."""
        return [
            item.strip().lower()
            for item in self.default_fallback_order.split(",")
            if item.strip()
        ]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings singleton."""
    return Settings()
