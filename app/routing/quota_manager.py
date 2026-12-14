"""In-memory token-bucket rate limiter and 429/5xx circuit-breaker cooldown manager."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.config import ProviderConfig


@dataclass
class ProviderQuotaState:
    """Mutable per-provider token bucket and circuit-breaker state."""

    rpm_limit: int
    tokens: float
    last_refill: float
    cooldown_until: float = 0.0
    consecutive_failures: int = 0
    last_error: str | None = None

    def refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.last_refill)
        if elapsed > 0:
            rate_per_sec = self.rpm_limit / 60.0
            self.tokens = min(float(self.rpm_limit), self.tokens + elapsed * rate_per_sec)
            self.last_refill = now


class QuotaManager:
    """Tracks RPM token buckets and 429/5xx cooldown circuit breakers per provider."""

    def __init__(
        self,
        provider_configs: dict[str, ProviderConfig],
        *,
        default_cooldown_seconds: float = 60.0,
        max_cooldown_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._default_cooldown = default_cooldown_seconds
        self._max_cooldown = max_cooldown_seconds
        now = self._clock()
        self._states: dict[str, ProviderQuotaState] = {
            name: ProviderQuotaState(
                rpm_limit=max(1, cfg.rpm_limit),
                tokens=float(max(1, cfg.rpm_limit)),
                last_refill=now,
            )
            for name, cfg in provider_configs.items()
        }

    def _get_state(self, provider: str) -> ProviderQuotaState | None:
        return self._states.get(provider)

    def cooldown_remaining(self, provider: str) -> float:
        """Return seconds remaining in circuit-breaker cooldown (0.0 if healthy)."""
        state = self._get_state(provider)
        if state is None:
            return 0.0
        remaining = state.cooldown_until - self._clock()
        return max(0.0, remaining)

    def is_available(self, provider: str) -> bool:
        """Return True if the provider is not in cooldown and has RPM quota."""
        state = self._get_state(provider)
        if state is None:
            return False
        now = self._clock()
        if now < state.cooldown_until:
            return False
        state.refill(now)
        return state.tokens >= 1.0

    def try_acquire(self, provider: str) -> bool:
        """Consume one request token if available; otherwise return False."""
        state = self._get_state(provider)
        if state is None:
            return False
        now = self._clock()
        if now < state.cooldown_until:
            return False
        state.refill(now)
        if state.tokens < 1.0:
            return False
        state.tokens -= 1.0
        return True

    def mark_rate_limited(
        self,
        provider: str,
        *,
        retry_after: float | None = None,
        reason: str | None = None,
    ) -> float:
        """Trip the circuit breaker on HTTP 429 and return applied cooldown seconds."""
        state = self._get_state(provider)
        if state is None:
            return 0.0
        now = self._clock()
        state.consecutive_failures += 1
        state.last_error = reason or "HTTP 429 rate limit"
        if retry_after is not None and retry_after > 0:
            cooldown = min(retry_after, self._max_cooldown)
        else:
            # Exponential backoff starting at default_cooldown_seconds
            cooldown = min(
                self._default_cooldown * (2 ** (state.consecutive_failures - 1)),
                self._max_cooldown,
            )
        state.cooldown_until = now + cooldown
        return cooldown

    def mark_unavailable(
        self,
        provider: str,
        *,
        reason: str | None = None,
    ) -> float:
        """Trip a shorter circuit breaker on 5xx or connection failures."""
        state = self._get_state(provider)
        if state is None:
            return 0.0
        now = self._clock()
        state.consecutive_failures += 1
        state.last_error = reason or "Upstream unavailable"
        base = min(self._default_cooldown, 15.0)
        cooldown = min(
            base * (2 ** (state.consecutive_failures - 1)),
            self._max_cooldown,
        )
        state.cooldown_until = now + cooldown
        return cooldown

    def record_success(self, provider: str) -> None:
        """Reset failure counters after a successful upstream response."""
        state = self._get_state(provider)
        if state is None:
            return
        state.consecutive_failures = 0
        state.cooldown_until = 0.0
        state.last_error = None

    def get_status(self) -> dict[str, dict[str, Any]]:
        """Return health and quota diagnostics for all registered providers."""
        now = self._clock()
        snapshot: dict[str, dict[str, Any]] = {}
        for name, state in self._states.items():
            state.refill(now)
            remaining = max(0.0, state.cooldown_until - now)
            snapshot[name] = {
                "available": remaining == 0.0 and state.tokens >= 1.0,
                "cooldown_remaining_s": round(remaining, 2),
                "tokens_remaining": round(state.tokens, 2),
                "rpm_limit": state.rpm_limit,
                "consecutive_failures": state.consecutive_failures,
                "last_error": state.last_error,
            }
        return snapshot
