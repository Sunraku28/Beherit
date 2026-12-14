"""Deterministic regex and entropy PII/secret scanner for privacy-scoped routing."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from app.providers.base import CanonicalMessage

Sensitivity = Literal["local_only", "cloud_safe"]

# Placeholder values that should not trigger false positives on credential assignments
_PLACEHOLDER_VALUES = {
    "changeme",
    "example",
    "placeholder",
    "your_api_key",
    "your-api-key",
    "your_key_here",
    "your_password",
    "your_secret",
    "your_token",
    "dummy",
    "fake",
    "test",
    "none",
    "null",
    "redacted",
}


@dataclass(frozen=True)
class ScanFinding:
    """A single detected sensitive pattern with a redacted preview for safe logging."""

    category: str
    rule: str
    redacted_preview: str


@dataclass
class ScanResult:
    """Aggregate sensitivity classification returned by `PIIScanner`."""

    sensitivity: Sensitivity
    findings: list[ScanFinding] = field(default_factory=list)
    scan_ms: float = 0.0

    @property
    def is_private(self) -> bool:
        return self.sensitivity == "local_only"

    @property
    def categories(self) -> list[str]:
        return sorted({f.category for f in self.findings})


@dataclass(frozen=True)
class _RegexRule:
    category: str
    name: str
    pattern: re.Pattern[str]


_STATIC_RULES: tuple[_RegexRule, ...] = (
    # Explicit user privacy directives
    _RegexRule(
        "user_flag",
        "explicit_local_tag",
        re.compile(
            r"(?:\[(?:private|local|local_only|confidential)\]|#local_only\b|\bDO NOT SEND TO CLOUD\b)",
            re.IGNORECASE,
        ),
    ),
    # Private cryptographic keys
    _RegexRule(
        "secret",
        "pem_private_key",
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED |PGP )?PRIVATE KEY-----"
        ),
    ),
    # Well-known API key prefixes
    _RegexRule(
        "api_key",
        "openai_key",
        re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b"),
    ),
    _RegexRule(
        "api_key",
        "anthropic_key",
        re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    ),
    _RegexRule(
        "api_key",
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ),
    _RegexRule(
        "api_key",
        "groq_api_key",
        re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),
    ),
    _RegexRule(
        "api_key",
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ),
    _RegexRule(
        "api_key",
        "github_token",
        re.compile(
            r"\b(?:ghp_[A-Za-z0-9]{36}|gho_[A-Za-z0-9]{36}|ghu_[A-Za-z0-9]{36}|ghs_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})\b"
        ),
    ),
    _RegexRule(
        "api_key",
        "slack_token",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    ),
    _RegexRule(
        "api_key",
        "stripe_key",
        re.compile(r"\b(?:sk|rk)_live_[0-9A-Za-z]{20,}\b"),
    ),
    _RegexRule(
        "api_key",
        "huggingface_token",
        re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    ),
    # Auth tokens & connection strings
    _RegexRule(
        "token",
        "jwt_token",
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
        ),
    ),
    _RegexRule(
        "token",
        "bearer_header",
        re.compile(r"\bAuthorization\s*:\s*Bearer\s+[A-Za-z0-9._\-]{16,}\b", re.IGNORECASE),
    ),
    _RegexRule(
        "credential",
        "connection_string_password",
        re.compile(
            r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^:\s/]+:[^@\s/]+@[^\s]+",
            re.IGNORECASE,
        ),
    ),
    # PII
    _RegexRule(
        "pii",
        "email_address",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    _RegexRule(
        "pii",
        "us_ssn",
        re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
    ),
    _RegexRule(
        "pii",
        "phone_number",
        re.compile(
            r"(?<!\w)(?:\+\d{1,3}[-.\s])?(?:\(\d{3}\)[-.\s]|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\w)"
        ),
    ),
)

# Captures key=value or key: value credential assignments (group 1 = raw secret value)
_CREDENTIAL_ASSIGN_RE = re.compile(
    r"(?i)\b(?:password|passwd|pwd|secret(?:_key)?|api[_-]?key|access[_-]?token|auth[_-]?token|private[_-]?key|client[_-]?secret)\b"
    r"\s*(?:=|:)\s*['\"]?([^\s'\",;}{]{8,})['\"]?"
)

# Candidate 13-19 digit sequences separated by optional spaces or dashes for Luhn check
_CREDIT_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

# High-entropy standalone token candidates (not URLs or file paths)
_ENTROPY_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_/.-])[A-Za-z0-9+/=_-]{24,}(?![A-Za-z0-9_/.-])")

# Standard UUIDs are high-entropy but are rarely secrets on their own
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

# Keywords indicating nearby high-entropy strings are likely credentials
_SECRET_CONTEXT_RE = re.compile(
    r"(?i)\b(?:key|token|secret|password|passwd|auth|bearer|credential|apikey|private)\b"
)


def _redact(value: str) -> str:
    """Return a non-sensitive preview (first 4 chars + masked tail)."""
    cleaned = value.strip()
    if len(cleaned) <= 6:
        return "***"
    return f"{cleaned[:4]}...***"


def _shannon_entropy(value: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _passes_luhn(digits: str) -> bool:
    """Validate a numeric string using the Luhn checksum algorithm."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _is_placeholder(value: str) -> bool:
    lower = value.strip().lower().strip("<>[]{}")
    if lower in _PLACEHOLDER_VALUES:
        return True
    if lower.startswith("your_") or lower.startswith("your-") or lower.startswith("<"):
        return True
    if len(set(lower)) <= 2:  # e.g. "xxxxxxxx" or "********"
        return True
    return False


def _has_mixed_char_classes(token: str) -> bool:
    """Require at least 3 character classes to avoid flagging camelCase identifiers."""
    has_lower = any(c.islower() for c in token)
    has_upper = any(c.isupper() for c in token)
    has_digit = any(c.isdigit() for c in token)
    has_symbol = any(c in "_-+=/." for c in token)
    return (int(has_lower) + int(has_upper) + int(has_digit) + int(has_symbol)) >= 3


class PIIScanner:
    """Deterministic local scanner classifying prompts as `local_only` or `cloud_safe`."""

    def __init__(
        self,
        *,
        contextual_entropy_threshold: float = 4.2,
        standalone_entropy_threshold: float = 4.5,
        enable_entropy_check: bool = True,
    ) -> None:
        self._contextual_entropy_threshold = contextual_entropy_threshold
        self._standalone_entropy_threshold = standalone_entropy_threshold
        self._enable_entropy_check = enable_entropy_check

    def scan_text(self, text: str) -> ScanResult:
        """Scan a single text string for PII, credentials, keys, and privacy flags."""
        started = time.perf_counter()
        if not text:
            return ScanResult(sensitivity="cloud_safe", findings=[], scan_ms=0.0)

        findings: list[ScanFinding] = []
        seen_keys: set[tuple[str, str]] = set()

        def _record(category: str, rule: str, matched: str) -> None:
            key = (category, rule)
            if key not in seen_keys:
                seen_keys.add(key)
                findings.append(
                    ScanFinding(
                        category=category,
                        rule=rule,
                        redacted_preview=_redact(matched),
                    )
                )

        # 1. Static regex rules (API keys, JWTs, PEM keys, emails, SSNs, phones, flags)
        for rule in _STATIC_RULES:
            match = rule.pattern.search(text)
            if match:
                _record(rule.category, rule.name, match.group(0))

        # 2. Credential assignment rules with placeholder filtering
        for match in _CREDENTIAL_ASSIGN_RE.finditer(text):
            secret_val = match.group(1)
            if not _is_placeholder(secret_val):
                _record("credential", "credential_assignment", secret_val)
                break

        # 3. Luhn-validated credit card numbers
        for match in _CREDIT_CARD_CANDIDATE_RE.finditer(text):
            raw = match.group(0)
            digits = re.sub(r"[^0-9]", "", raw)
            if _passes_luhn(digits):
                _record("pii", "credit_card", digits)
                break

        # 4. High-entropy secret detection (catches unknown/custom tokens)
        if self._enable_entropy_check:
            for match in _ENTROPY_TOKEN_RE.finditer(text):
                token = match.group(0)
                if _UUID_RE.match(token) or _is_placeholder(token):
                    continue
                if not _has_mixed_char_classes(token):
                    continue
                entropy = _shannon_entropy(token)
                window_start = max(0, match.start() - 40)
                context_window = text[window_start : match.start()]
                has_secret_ctx = bool(_SECRET_CONTEXT_RE.search(context_window))

                if (
                    has_secret_ctx and entropy >= self._contextual_entropy_threshold
                ) or (
                    len(token) >= 32 and entropy >= self._standalone_entropy_threshold
                ):
                    _record("secret", "high_entropy_token", token)
                    break

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        sensitivity: Sensitivity = "local_only" if findings else "cloud_safe"
        return ScanResult(
            sensitivity=sensitivity,
            findings=findings,
            scan_ms=round(elapsed_ms, 3),
        )

    def scan_messages(self, messages: Sequence[CanonicalMessage]) -> ScanResult:
        """Scan all messages in an incoming chat request.

        If any message contains sensitive data, the entire turn is hard-locked
        to `local_only` so no private context can ever be forwarded to cloud.
        """
        started = time.perf_counter()
        all_findings: list[ScanFinding] = []
        seen_keys: set[tuple[str, str]] = set()

        for msg in messages:
            text = msg.text_content()
            if not text:
                continue
            result = self.scan_text(text)
            for finding in result.findings:
                key = (finding.category, finding.rule)
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_findings.append(finding)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        sensitivity: Sensitivity = "local_only" if all_findings else "cloud_safe"
        return ScanResult(
            sensitivity=sensitivity,
            findings=all_findings,
            scan_ms=round(elapsed_ms, 3),
        )
