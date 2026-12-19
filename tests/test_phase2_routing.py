"""Phase 2 tests for PII scanner, ONNX classifier helpers, and 2-stage waterfall routing."""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from app.config import Settings
from app.main import create_app
from app.routing.classifier import (
    ClassificationResult,
    compute_complexity_score,
    slice_head_tail,
)
from app.routing.pii_scanner import PIIScanner


class StubClassifier:
    """Deterministic stub classifier that records inputs and returns fixed scores."""

    def __init__(self, score: float, label: str = "strong") -> None:
        self.score = score
        self.label = label
        self.seen_prompts: list[str] = []

    async def classify(self, prompt: str) -> ClassificationResult:
        self.seen_prompts.append(prompt)
        return ClassificationResult(
            score=self.score,
            label=self.label,
            probabilities={"strong": self.score, "weak": round(1.0 - self.score, 4)},
            latency_ms=1.25,
            token_count=len(prompt.split()),
            truncated=False,
            backend="onnx",
        )

    def get_status(self) -> dict:
        return {"model_id": "stub", "backend": "onnx", "onnx_loaded": True}

    def close(self) -> None:
        return None


def _make_settings(*, ollama_max_context: int = 8192) -> Settings:
    return Settings(
        OLLAMA_BASE_URL="http://ollama.local/v1",
        OLLAMA_MODEL="qwen2.5-coder:7b",
        OLLAMA_MAX_CONTEXT=ollama_max_context,
        GOOGLE_API_KEY="test-gemini-key",
        GEMINI_BASE_URL="https://gemini.local/v1beta",
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GROQ_API_KEY=None,
        DEFAULT_FALLBACK_ORDER="ollama,gemini",
        COMPLEXITY_THRESHOLD=0.55,
        HYSTERESIS_TAU_UP=0.70,
        PROVIDER_COOLDOWN_SECONDS=30.0,
    )


def _attach_mock_transport(app, handler) -> None:
    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.http_client = mock_client
    for adapter in app.state.providers.values():
        adapter.client = mock_client


def _ollama_ok(content: str = "local reply") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "qwen2.5-coder:7b",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        },
    )


def _gemini_ok(content: str = "cloud reply") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": content}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 5,
                "candidatesTokenCount": 3,
                "totalTokenCount": 8,
            },
        },
    )


# ---------------------------------------------------------------------------
# Unit tests: PIIScanner
# ---------------------------------------------------------------------------


def test_pii_scanner_detects_secrets_and_pii_and_redacts() -> None:
    scanner = PIIScanner()

    sensitive_samples = [
        ("Use key sk-proj-1234567890abcdefghijklmnop", "api_key"),
        ("AWS key AKIAIOSFODNN7EXAMPLE", "api_key"),
        ("Contact alice.smith@company.org for access", "pii"),
        ("My SSN is 123-45-6789", "pii"),
        ("postgres://admin:S3cr3tPass!@db.internal:5432/prod", "credential"),
        ("[private] Summarize my medical notes", "user_flag"),
        ("Card number 4532-0151-1283-0366", "pii"),
        ("password = 'MySuperSecretPassword99'", "credential"),
    ]

    for sample, expected_cat in sensitive_samples:
        res = scanner.scan_text(sample)
        assert res.sensitivity == "local_only", f"Expected local_only for: {sample}"
        assert expected_cat in res.categories, f"Missing {expected_cat} in {res.categories}"
        # Never expose full secrets in redacted previews
        for finding in res.findings:
            assert finding.redacted_preview.endswith("***")


def test_pii_scanner_avoids_common_false_positives() -> None:
    scanner = PIIScanner()

    safe_samples = [
        "Explain how B-trees work in PostgreSQL.",
        "Set api_key = 'your_api_key' in your .env.example file.",
        "Request ID: 550e8400-e29b-41d4-a716-446655440000",
        "Order reference 1111-2222-3333-4445 failed validation.",
        "Write a Python function calculateAverageScore(values).",
    ]

    for sample in safe_samples:
        res = scanner.scan_text(sample)
        assert res.sensitivity == "cloud_safe", f"False positive on: {sample} -> {res.findings}"


# ---------------------------------------------------------------------------
# Unit tests: Classifier slicing & logit mapping
# ---------------------------------------------------------------------------


def test_slice_head_tail_preserves_bos_eos_and_budget() -> None:
    tokens = [101] + list(range(1, 21)) + [102]  # 22 tokens total
    sliced, truncated = slice_head_tail(tokens, max_tokens=10)
    assert truncated is True
    assert len(sliced) == 10
    assert sliced[0] == 101
    assert sliced[-1] == 102
    # Body budget = 8 -> head 4 ([1,2,3,4]) + tail 4 ([17,18,19,20])
    assert sliced == [101, 1, 2, 3, 4, 17, 18, 19, 20, 102]

    short, short_trunc = slice_head_tail([101, 5, 6, 102], max_tokens=10)
    assert short_trunc is False
    assert short == [101, 5, 6, 102]


def test_compute_complexity_score_3class_routellm_layout() -> None:
    # Strong dominant (index 0)
    score_high, label_high, _ = compute_complexity_score(np.array([5.0, 0.0, -5.0]))
    assert score_high > 0.95
    assert label_high == "strong"

    # Weak dominant (index 2)
    score_low, label_low, _ = compute_complexity_score(np.array([-5.0, 0.0, 5.0]))
    assert score_low < 0.05
    assert label_low == "weak"

    # Tie dominant (index 1) -> ~0.5
    score_mid, label_mid, _ = compute_complexity_score(np.array([-4.0, 5.0, -4.0]))
    assert 0.45 <= score_mid <= 0.55
    assert label_mid == "tie"


# ---------------------------------------------------------------------------
# Integration tests: 2-Stage Waterfall & Privacy Enforcement
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage1_privacy_hard_locks_local_even_on_explicit_cloud_model() -> None:
    called_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        if "gemini.local" in str(request.url):
            raise AssertionError("PRIVACY BREACH: Cloud endpoint was called for local_only turn!")
        return _ollama_ok("Handled privately on local GPU")

    app = create_app(_make_settings(), load_classifier=False)
    async with app.router.lifespan_context(app):
        _attach_mock_transport(app, handler)
        stub = StubClassifier(score=0.99)
        app.state.classifier = stub
        app.state.router.classifier = stub

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"X-Preferred-Provider": "gemini"},
                json={
                    "model": "gemini",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Debug this script with AWS key AKIAIOSFODNN7EXAMPLE",
                        }
                    ],
                },
            )
            assert resp.status_code == 200
            assert resp.headers["X-Router-Provider"] == "ollama"
            assert resp.headers["X-Router-Sensitivity"] == "local_only"
            assert resp.headers["X-Router-Stage"] == "stage1_privacy"
            assert resp.headers["X-Router-Complexity"] == "skipped"
            assert "api_key" in resp.headers["X-Router-Reason"]
            # Classifier must be short-circuited on Stage 1 privacy lock
            assert stub.seen_prompts == []
            assert all("ollama.local" in url for url in called_urls)


@pytest.mark.asyncio
async def test_privacy_locked_request_fails_closed_when_local_down() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "gemini.local" in str(request.url):
            raise AssertionError("PRIVACY BREACH: Fell back to cloud when local failed!")
        return httpx.Response(503, text="Ollama offline")

    app = create_app(_make_settings(), load_classifier=False)
    async with app.router.lifespan_context(app):
        _attach_mock_transport(app, handler)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Email me at dev@secret.io"}],
                },
            )
            assert resp.status_code == 503
            assert resp.json()["error"]["type"] == "privacy_local_unavailable"


@pytest.mark.asyncio
async def test_stage1_quota_guard_forces_local_when_cloud_in_cooldown() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "ollama.local" in str(request.url)
        return _ollama_ok("Local while cloud cooled down")

    app = create_app(_make_settings(), load_classifier=False)
    async with app.router.lifespan_context(app):
        _attach_mock_transport(app, handler)
        stub = StubClassifier(score=0.95)
        app.state.router.classifier = stub
        app.state.quota_manager.mark_rate_limited("gemini", retry_after=60.0)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "Design Raft"}]},
            )
            assert resp.status_code == 200
            assert resp.headers["X-Router-Provider"] == "ollama"
            assert resp.headers["X-Router-Stage"] == "stage1_quota"
            assert resp.headers["X-Router-Complexity"] == "skipped"
            assert stub.seen_prompts == []


@pytest.mark.asyncio
async def test_stage1_context_ceiling_forces_cloud_for_large_safe_prompt() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "gemini.local" in str(request.url)
        return _gemini_ok("Handled large context on cloud")

    # Small local max_context=512 so a ~600-token safe prompt triggers Guard 3
    app = create_app(_make_settings(ollama_max_context=512), load_classifier=False)
    async with app.router.lifespan_context(app):
        _attach_mock_transport(app, handler)
        stub = StubClassifier(score=0.10)
        app.state.router.classifier = stub

        large_safe_text = " ".join(["architecture"] * 600)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": large_safe_text}]},
            )
            assert resp.status_code == 200
            assert resp.headers["X-Router-Provider"] == "gemini"
            assert resp.headers["X-Router-Stage"] == "stage1_context"
            assert resp.headers["X-Router-Complexity"] == "skipped"
            assert stub.seen_prompts == []


@pytest.mark.asyncio
async def test_stage2_ml_routes_by_complexity_and_classifies_only_latest_user_turn() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "gemini.local" in str(request.url):
            return _gemini_ok("Cloud complex answer")
        return _ollama_ok("Local simple answer")

    app = create_app(_make_settings(), load_classifier=False)
    async with app.router.lifespan_context(app):
        _attach_mock_transport(app, handler)
        transport = httpx.ASGITransport(app=app)

        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Low complexity -> Ollama
            low_stub = StubClassifier(score=0.18, label="weak")
            app.state.router.classifier = low_stub
            r_low = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [
                        {"role": "user", "content": "Old huge architecture question"},
                        {"role": "assistant", "content": "Long previous answer"},
                        {"role": "user", "content": "What is 2 + 2?"},
                    ],
                },
            )
            assert r_low.status_code == 200
            assert r_low.headers["X-Router-Provider"] == "ollama"
            assert r_low.headers["X-Router-Stage"] == "stage2_ml"
            assert r_low.headers["X-Router-Complexity"] == "0.1800"
            assert r_low.headers["X-Router-Sensitivity"] == "cloud_safe"
            # Verify only the latest user intent was classified
            assert low_stub.seen_prompts == ["What is 2 + 2?"]

            # 2. High complexity -> Gemini
            high_stub = StubClassifier(score=0.84, label="strong")
            app.state.router.classifier = high_stub
            r_high = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [
                        {"role": "user", "content": "Prove correctness of Paxos consensus."}
                    ],
                },
            )
            assert r_high.status_code == 200
            assert r_high.headers["X-Router-Provider"] == "gemini"
            assert r_high.headers["X-Router-Stage"] == "stage2_ml"
            assert r_high.headers["X-Router-Complexity"] == "0.8400"
            assert high_stub.seen_prompts == ["Prove correctness of Paxos consensus."]
