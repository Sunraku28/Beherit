"""CPU-only ONNX prompt complexity classifier with head+tail slicing and threadpool execution."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download, list_repo_files
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

ClassifierBackend = Literal["onnx", "heuristic_fallback"]

# Preferred ONNX filenames in order of preference (FP16 tiny -> FP32 -> quantized)
_PREFERRED_ONNX_FILES: tuple[str, ...] = (
    "onnx/model_fp16.onnx",
    "model_fp16.onnx",
    "onnx/model.onnx",
    "model.onnx",
    "onnx/model_quantized.onnx",
    "model_quantized.onnx",
)

# Heuristic cues used ONLY if the ONNX model is unavailable (e.g. offline mode)
_COMPLEX_CUES_RE = re.compile(
    r"(?i)\b(?:architect|architecture|prove|proof|theorem|optimize|complexity|concurrency|"
    r"deadlock|distributed|refactor|debug|algorithm|dynamic programming|benchmark|"
    r"security audit|trade-?offs?|step[- ]by[- ]step|system design|implement|kubernetes|sql query)\b"
)


@dataclass(frozen=True)
class ClassificationResult:
    """Output of prompt complexity scoring."""

    score: float  # Continuous complexity score in [0.0, 1.0]
    label: str  # e.g. "strong", "tie", "weak"
    probabilities: dict[str, float]
    latency_ms: float
    token_count: int
    truncated: bool
    backend: ClassifierBackend


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))))


def slice_head_tail(
    input_ids: list[int],
    max_tokens: int,
    *,
    has_bos: bool = True,
    has_eos: bool = True,
) -> tuple[list[int], bool]:
    """Slice token IDs using head+tail strategy when exceeding `max_tokens`.

    Preserves leading BOS/CLS and trailing EOS/SEP tokens when present so the
    classifier sees both the task framing (head) and final instructions (tail).
    """
    if max_tokens <= 0 or len(input_ids) <= max_tokens:
        return input_ids, False

    prefix = [input_ids[0]] if has_bos and len(input_ids) >= 1 else []
    suffix = [input_ids[-1]] if has_eos and len(input_ids) >= 2 else []
    body_start = len(prefix)
    body_end = len(input_ids) - len(suffix)
    body = input_ids[body_start:body_end]

    budget = max(1, max_tokens - len(prefix) - len(suffix))
    head_len = budget // 2
    tail_len = budget - head_len

    sliced_body = body[:head_len] + (body[-tail_len:] if tail_len > 0 else [])
    return prefix + sliced_body + suffix, True


def compute_complexity_score(
    logits: np.ndarray,
    id2label: dict[int, str] | None = None,
) -> tuple[float, str, dict[str, float]]:
    """Map raw classifier logits into a normalized `[0.0, 1.0]` complexity score.

    Supports:
    - 3-class RouteLLM / Tamarillo layout: index 0 = strong, 1 = tie, 2 = weak
      -> continuous score `S = p_strong + 0.5 * p_tie`.
    - 2-class binary classification: index 1 = complex (or label-matched).
    - 1-output regression / binary logit: `sigmoid(logit)`.
    """
    vec = np.asarray(logits, dtype=np.float32).reshape(-1)
    n = vec.shape[0]
    labels = id2label or {}

    if n == 1:
        score = _sigmoid(float(vec[0]))
        label = "strong" if score >= 0.5 else "weak"
        return round(score, 4), label, {"strong": round(score, 4), "weak": round(1.0 - score, 4)}

    probs = _softmax(vec)

    if n == 3:
        # Check whether config explicitly labels strong/complex vs RouteLLM default (0=strong, 1=tie, 2=weak)
        lower_labels = {i: labels.get(i, "").lower() for i in range(3)}
        strong_idx = next(
            (i for i, lbl in lower_labels.items() if any(k in lbl for k in ("strong", "complex", "hard", "frontier"))),
            0,
        )
        weak_idx = next(
            (i for i, lbl in lower_labels.items() if any(k in lbl for k in ("weak", "simple", "easy", "fast"))),
            2 if strong_idx == 0 else 0,
        )
        tie_idx = next(i for i in range(3) if i not in (strong_idx, weak_idx))

        p_strong = float(probs[strong_idx])
        p_tie = float(probs[tie_idx])
        p_weak = float(probs[weak_idx])
        score = float(np.clip(p_strong + 0.5 * p_tie, 0.0, 1.0))

        prob_map = {
            "strong": round(p_strong, 4),
            "tie": round(p_tie, 4),
            "weak": round(p_weak, 4),
        }
        top_label = max(prob_map, key=lambda k: prob_map[k])
        return round(score, 4), top_label, prob_map

    # Generic N-class fallback (including binary N=2)
    if n == 2:
        p_complex = float(probs[1])
        label = "strong" if p_complex >= 0.5 else "weak"
        return (
            round(p_complex, 4),
            label,
            {"weak": round(float(probs[0]), 4), "strong": round(p_complex, 4)},
        )

    # Weighted ordinal expectation across N classes (0 -> 0.0, N-1 -> 1.0)
    weights = np.linspace(0.0, 1.0, n, dtype=np.float32)
    score = float(np.clip(np.dot(probs, weights), 0.0, 1.0))
    top_idx = int(np.argmax(probs))
    top_label = labels.get(top_idx, f"class_{top_idx}")
    prob_map = {labels.get(i, f"class_{i}"): round(float(probs[i]), 4) for i in range(n)}
    return round(score, 4), top_label, prob_map


def _heuristic_score(prompt: str) -> ClassificationResult:
    """Lightweight deterministic fallback when ONNX runtime weights aren't loaded."""
    started = time.perf_counter()
    text = prompt.strip()
    word_count = len(text.split())
    code_fences = text.count("```") // 2
    cue_hits = len(_COMPLEX_CUES_RE.findall(text))
    question_marks = text.count("?")

    score = 0.15
    score += min(0.35, word_count / 250.0)
    score += min(0.25, code_fences * 0.15)
    score += min(0.30, cue_hits * 0.12)
    if question_marks >= 3:
        score += 0.10
    score = round(float(min(0.98, max(0.05, score))), 4)
    label = "strong" if score >= 0.6 else ("tie" if score >= 0.35 else "weak")
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)

    return ClassificationResult(
        score=score,
        label=label,
        probabilities={"strong": score, "weak": round(1.0 - score, 4)},
        latency_ms=elapsed_ms,
        token_count=word_count,
        truncated=False,
        backend="heuristic_fallback",
    )


class ComplexityClassifier:
    """CPU-only ONNX prompt complexity classifier backed by a bounded threadpool."""

    def __init__(
        self,
        model_id: str = "Tamarillo/prompt-complexity-router-tiny-en",
        *,
        max_tokens: int = 2048,
        cpu_threads: int = 4,
        max_workers: int = 2,
        cache_dir: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.max_tokens = max_tokens
        self._cpu_threads = cpu_threads
        self._cache_dir = cache_dir
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="onnx-classifier"
        )

        self._session: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._input_names: set[str] = set()
        self._id2label: dict[int, str] = {}
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None and self._tokenizer is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _resolve_onnx_filename(self) -> str:
        """Inspect repo files to pick the best available ONNX artifact."""
        files = set(list_repo_files(self.model_id))
        for candidate in _PREFERRED_ONNX_FILES:
            if candidate in files:
                return candidate
        onnx_files = sorted(f for f in files if f.endswith(".onnx"))
        if not onnx_files:
            raise FileNotFoundError(
                f"No .onnx model file found in Hugging Face repo '{self.model_id}'."
            )
        return onnx_files[0]

    def load_sync(self) -> bool:
        """Download (if uncached) and initialize the CPU ONNX session + tokenizer."""
        started = time.perf_counter()
        try:
            onnx_filename = self._resolve_onnx_filename()
            onnx_path = hf_hub_download(
                repo_id=self.model_id,
                filename=onnx_filename,
                cache_dir=self._cache_dir,
            )
            tokenizer_path = hf_hub_download(
                repo_id=self.model_id,
                filename="tokenizer.json",
                cache_dir=self._cache_dir,
            )

            # Optional external data file (e.g. model.onnx_data) if present
            try:
                repo_files = set(list_repo_files(self.model_id))
                ext_data = f"{onnx_filename}_data"
                if ext_data in repo_files:
                    hf_hub_download(
                        repo_id=self.model_id,
                        filename=ext_data,
                        cache_dir=self._cache_dir,
                    )
            except Exception:
                pass

            # Parse config.json for id2label and max_position_embeddings
            try:
                config_path = hf_hub_download(
                    repo_id=self.model_id,
                    filename="config.json",
                    cache_dir=self._cache_dir,
                )
                cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
                raw_map = cfg.get("id2label") or {}
                self._id2label = {int(k): str(v) for k, v in raw_map.items()}
                model_max = cfg.get("max_position_embeddings")
                if isinstance(model_max, int) and 64 <= model_max < self.max_tokens:
                    self.max_tokens = model_max
            except Exception as cfg_exc:
                logger.debug("Could not parse config.json for %s: %s", self.model_id, cfg_exc)

            tokenizer = Tokenizer.from_file(tokenizer_path)
            # Disable internal truncation so we control head+tail slicing explicitly
            tokenizer.no_truncation()
            tokenizer.no_padding()

            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = self._cpu_threads
            sess_options.inter_op_num_threads = 1
            sess_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )

            session = ort.InferenceSession(
                onnx_path,
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )

            self._tokenizer = tokenizer
            self._session = session
            self._input_names = {inp.name for inp in session.get_inputs()}
            self._load_error = None

            elapsed = (time.perf_counter() - started) * 1000.0
            logger.info(
                "Loaded CPU ONNX complexity classifier '%s' (%s, max_tokens=%d) in %.1f ms",
                self.model_id,
                onnx_filename,
                self.max_tokens,
                elapsed,
            )
            return True

        except Exception as exc:
            self._session = None
            self._tokenizer = None
            self._load_error = str(exc)
            logger.warning(
                "Failed to load ONNX complexity classifier '%s' (%s). "
                "Falling back to deterministic heuristic scorer.",
                self.model_id,
                exc,
            )
            return False

    async def load(self) -> bool:
        """Async wrapper around `load_sync()` executed in the worker threadpool."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.load_sync)

    def classify_sync(self, prompt: str) -> ClassificationResult:
        """Score a single user prompt synchronously on CPU."""
        if not prompt or not prompt.strip():
            return ClassificationResult(
                score=0.0,
                label="weak",
                probabilities={"strong": 0.0, "weak": 1.0},
                latency_ms=0.0,
                token_count=0,
                truncated=False,
                backend="onnx" if self.is_loaded else "heuristic_fallback",
            )

        if not self.is_loaded:
            return _heuristic_score(prompt)

        started = time.perf_counter()
        assert self._tokenizer is not None and self._session is not None

        encoding = self._tokenizer.encode(prompt, add_special_tokens=True)
        raw_ids = list(encoding.ids)
        sliced_ids, truncated = slice_head_tail(raw_ids, self.max_tokens)

        seq_len = len(sliced_ids)
        input_ids = np.array([sliced_ids], dtype=np.int64)
        attention_mask = np.ones((1, seq_len), dtype=np.int64)

        feeds: dict[str, Any] = {}
        if "input_ids" in self._input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros((1, seq_len), dtype=np.int64)

        outputs = self._session.run(None, feeds)
        logits = outputs[0]
        score, label, probs = compute_complexity_score(logits, self._id2label)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)

        return ClassificationResult(
            score=score,
            label=label,
            probabilities=probs,
            latency_ms=elapsed_ms,
            token_count=seq_len,
            truncated=truncated,
            backend="onnx",
        )

    async def classify(self, prompt: str) -> ClassificationResult:
        """Run CPU ONNX inference off the FastAPI event loop."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.classify_sync, prompt)

    def get_status(self) -> dict[str, Any]:
        """Return classifier health info for `/health` diagnostics."""
        return {
            "model_id": self.model_id,
            "backend": "onnx" if self.is_loaded else "heuristic_fallback",
            "onnx_loaded": self.is_loaded,
            "max_tokens": self.max_tokens,
            "load_error": self._load_error,
        }

    def close(self) -> None:
        """Shut down the worker threadpool cleanly."""
        self._executor.shutdown(wait=False)
