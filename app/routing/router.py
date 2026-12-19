"""Two-stage waterfall routing engine with deterministic guards and CPU ONNX scoring."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import tiktoken

from app.config import Settings
from app.providers.base import BaseProviderAdapter, CanonicalMessage, ChatCompletionRequest
from app.routing.classifier import ClassificationResult, ComplexityClassifier
from app.routing.pii_scanner import PIIScanner, Sensitivity
from app.routing.quota_manager import QuotaManager

logger = logging.getLogger(__name__)

RoutingStage = Literal[
    "stage1_privacy",
    "explicit_override",
    "stage1_quota",
    "stage1_context",
    "stage2_ml",
]


@dataclass(frozen=True)
class RoutingDecision:
    """Structured routing output consumed by the chat API and telemetry logs."""

    candidates: list[tuple[str, str | None]]
    sensitivity: Sensitivity
    stage: RoutingStage
    reason: str
    estimated_tokens: int
    routing_latency_ms: float
    threshold_used: float
    privacy_locked: bool = False
    pii_categories: list[str] = field(default_factory=list)
    complexity_score: float | None = None
    complexity_label: str | None = None
    classifier_backend: str | None = None

    @property
    def selected_provider(self) -> str | None:
        return self.candidates[0][0] if self.candidates else None


@lru_cache(maxsize=1)
def _get_tiktoken_encoding():
    """Load and cache `cl100k_base` for fast token estimation; return None if offline."""
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:
        logger.debug("tiktoken encoding unavailable (%s); using char/4 approximation.", exc)
        return None


def estimate_text_tokens(text: str) -> int:
    """Fast token estimate using tiktoken with a deterministic char/4 fallback."""
    if not text:
        return 0
    enc = _get_tiktoken_encoding()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return max(1, (len(text) + 3) // 4)


def estimate_messages_tokens(messages: Sequence[CanonicalMessage]) -> int:
    """Estimate total input tokens for a sequence of canonical messages."""
    total = 3  # priming tokens
    for msg in messages:
        total += 4  # per-message framing overhead
        total += estimate_text_tokens(msg.text_content())
        if msg.name:
            total += estimate_text_tokens(msg.name) + 1
    return total


def extract_latest_user_prompt(messages: Sequence[CanonicalMessage]) -> str:
    """Extract only the latest user turn text for Stage 2 intent classification."""
    for msg in reversed(messages):
        if msg.role == "user":
            text = msg.text_content().strip()
            if text:
                return text
    # Fallback to last non-empty message if no user role exists
    for msg in reversed(messages):
        text = msg.text_content().strip()
        if text:
            return text
    return ""


class HybridRouter:
    """Two-stage waterfall router deciding local vs. cloud provider execution."""

    def __init__(
        self,
        settings: Settings,
        providers: dict[str, BaseProviderAdapter],
        quota_manager: QuotaManager,
        pii_scanner: PIIScanner,
        classifier: ComplexityClassifier,
    ) -> None:
        self.settings = settings
        self.providers = providers
        self.quota_manager = quota_manager
        self.pii_scanner = pii_scanner
        self.classifier = classifier

    def _ordered_providers_by_kind(self) -> tuple[list[str], list[str]]:
        """Partition active providers into ordered `(local_names, cloud_names)`."""
        order = self.settings.get_fallback_order()
        ordered_all: list[str] = []
        seen: set[str] = set()
        for name in order:
            if name in self.providers and name not in seen:
                ordered_all.append(name)
                seen.add(name)
        for name in self.providers:
            if name not in seen:
                ordered_all.append(name)
                seen.add(name)

        local_names = [
            name for name in ordered_all if self.providers[name].config.kind == "local"
        ]
        cloud_names = [
            name for name in ordered_all if self.providers[name].config.kind == "cloud"
        ]
        return local_names, cloud_names

    def _resolve_explicit_target(
        self,
        requested_model: str,
        preferred_provider: str | None,
    ) -> tuple[str, str | None] | None:
        """Resolve an explicit non-auto provider/model target if specified."""
        if preferred_provider:
            pref = preferred_provider.strip().lower()
            if pref in self.providers:
                return (pref, None)

        raw_model = requested_model.strip()
        lower_model = raw_model.lower()
        if not lower_model or lower_model == "auto":
            return None

        if "/" in raw_model:
            prefix, sub_model = raw_model.split("/", 1)
            prefix_lower = prefix.lower()
            if prefix_lower in self.providers and sub_model:
                return (prefix_lower, sub_model)

        if lower_model in self.providers:
            return (lower_model, None)

        for name, adapter in self.providers.items():
            if adapter.model.lower() == lower_model:
                return (name, raw_model)

        return None

    async def route(
        self,
        request: ChatCompletionRequest,
        *,
        preferred_provider: str | None = None,
        last_provider: str | None = None,
        turn_count: int = 1,
    ) -> RoutingDecision:
        """Execute the 2-stage waterfall to select provider candidates."""
        started = time.perf_counter()
        local_names, cloud_names = self._ordered_providers_by_kind()

        # Step 1: Deterministic PII / secret scan across the entire prompt payload
        scan = self.pii_scanner.scan_messages(request.messages)
        prompt_tokens = estimate_messages_tokens(request.messages)

        base_threshold = self.settings.complexity_threshold
        effective_threshold = (
            max(base_threshold, self.settings.hysteresis_tau_up)
            if last_provider in local_names and turn_count > 1
            else base_threshold
        )

        # ------------------------------------------------------------------
        # STAGE 1 — GUARD 1: Privacy Hard Lock (0-2 ms)
        # Sensitive turns are ALWAYS hard-locked to local providers only.
        # ------------------------------------------------------------------
        if scan.is_private:
            candidates = [(name, None) for name in local_names]
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return RoutingDecision(
                candidates=candidates,
                sensitivity="local_only",
                stage="stage1_privacy",
                reason=f"privacy_lock:{','.join(scan.categories)}",
                estimated_tokens=prompt_tokens,
                routing_latency_ms=elapsed_ms,
                threshold_used=effective_threshold,
                privacy_locked=True,
                pii_categories=scan.categories,
            )

        # Explicit client override (only permitted once confirmed cloud_safe)
        explicit = self._resolve_explicit_target(request.model, preferred_provider)
        if explicit is not None:
            target_name, model_override = explicit
            candidates: list[tuple[str, str | None]] = [(target_name, model_override)]
            for name in self.settings.get_fallback_order():
                if name in self.providers and name != target_name:
                    candidates.append((name, None))
            for name in self.providers:
                if name != target_name and all(c[0] != name for c in candidates):
                    candidates.append((name, None))

            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return RoutingDecision(
                candidates=candidates,
                sensitivity="cloud_safe",
                stage="explicit_override",
                reason=f"explicit_target:{target_name}",
                estimated_tokens=prompt_tokens,
                routing_latency_ms=elapsed_ms,
                threshold_used=effective_threshold,
                privacy_locked=False,
            )

        # ------------------------------------------------------------------
        # STAGE 1 — GUARD 2: Cloud Quota & Health Check (0-2 ms)
        # If no cloud provider is healthy/available, force local immediately.
        # ------------------------------------------------------------------
        available_cloud = [
            name for name in cloud_names if self.quota_manager.is_available(name)
        ]
        unavailable_cloud = [name for name in cloud_names if name not in available_cloud]

        if not available_cloud:
            candidates = [(name, None) for name in local_names]
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return RoutingDecision(
                candidates=candidates,
                sensitivity="cloud_safe",
                stage="stage1_quota",
                reason="all_cloud_unavailable_or_throttled",
                estimated_tokens=prompt_tokens,
                routing_latency_ms=elapsed_ms,
                threshold_used=effective_threshold,
                privacy_locked=False,
            )

        # ------------------------------------------------------------------
        # STAGE 1 — GUARD 3: Local Context Ceiling Check (0-2 ms)
        # If required context exceeds local max_context (and turn is cloud_safe),
        # force cloud immediately without invoking the classifier.
        # ------------------------------------------------------------------
        local_max_ctx = (
            max(self.providers[n].config.max_context for n in local_names)
            if local_names
            else 0
        )
        reserved_output = min(
            request.effective_max_tokens or 1024,
            max(256, local_max_ctx // 4) if local_max_ctx > 0 else 1024,
        )
        required_tokens = prompt_tokens + reserved_output

        if not local_names or required_tokens > local_max_ctx:
            candidates = [(name, None) for name in available_cloud + unavailable_cloud]
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return RoutingDecision(
                candidates=candidates,
                sensitivity="cloud_safe",
                stage="stage1_context",
                reason=(
                    "no_local_provider"
                    if not local_names
                    else f"context_exceeds_local:{required_tokens}>{local_max_ctx}"
                ),
                estimated_tokens=required_tokens,
                routing_latency_ms=elapsed_ms,
                threshold_used=effective_threshold,
                privacy_locked=False,
            )

        # ------------------------------------------------------------------
        # STAGE 2: CPU ONNX Complexity Classification (~10-20 ms)
        # Classify only the latest user intent, never the full chat history.
        # ------------------------------------------------------------------
        latest_prompt = extract_latest_user_prompt(request.messages)
        result: ClassificationResult = await self.classifier.classify(latest_prompt)

        if result.score >= effective_threshold:
            ordered = available_cloud + unavailable_cloud + local_names
            reason = (
                f"complexity_high:{result.score:.3f}>={effective_threshold:.2f}"
            )
        else:
            ordered = local_names + available_cloud + unavailable_cloud
            reason = (
                f"complexity_low:{result.score:.3f}<{effective_threshold:.2f}"
            )

        candidates = [(name, None) for name in ordered]
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)

        return RoutingDecision(
            candidates=candidates,
            sensitivity="cloud_safe",
            stage="stage2_ml",
            reason=reason,
            estimated_tokens=required_tokens,
            routing_latency_ms=elapsed_ms,
            threshold_used=effective_threshold,
            privacy_locked=False,
            complexity_score=result.score,
            complexity_label=result.label,
            classifier_backend=result.backend,
        )
