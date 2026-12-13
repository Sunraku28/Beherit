# Beherit — Hybrid Local-Cloud LLM Router

Drop-in, OpenAI-compatible local proxy server (`POST /v1/chat/completions`) that routes prompts between a local LLM runtime (Ollama / llama.cpp) and cloud LLM APIs (Groq, Google Gemini, etc.) with privacy-scoped shared memory backed by PostgreSQL + `pgvector`.

## Architecture & Phases

- **Phase 1**: Core Proxy + SSE Streaming + 429 Circuit-Breaker Fallback
- **Phase 2**: Routing Engine (Deterministic PII Scanner + CPU ONNX Complexity Classifier + 2-Stage Waterfall)
- **Phase 3**: Shared Memory + Strict Privacy Scoping (`local_only` vs. `cloud_safe`)
- **Phase 4**: KV-Cache Hysteresis, Async Memory Consolidation & Evaluation Harness

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
