---
title: OpenEnv AI Code Review
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# 🔍 AI Code Review Environment

**A production-hardened OpenEnv-compliant reinforcement learning environment for AI code review.**

> *Agents learn to review Python code, identify bugs, propose fixes, and submit structured reviews — scored by a deterministic, AST-aware grader.*

![OpenEnv](https://img.shields.io/badge/OpenEnv-v1-blue)
![CI/CD](https://img.shields.io/badge/CI%2FCD-passing-brightgreen)
![Python](https://img.shields.io/badge/Python-3.10+-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 🎯 Overview

The AI Code Review Environment is a production-quality RL environment where agents act as code reviewers. It features a complete FastAPI back-end, token-bucket rate limiting, and a deterministic grading engine.

### Key Features

| Feature | Description |
|---|---|
| **Deterministic Grader** | AST-aware grading that ignores spacing but catches logical deviations. |
| **Fail-Safe Auth** | Middleware-enforced `X-API-Key` and `Bearer` token protection. |
| **Rate Limiting** | Token-bucket defense against runaway agent scripts. |
| **33 Task Bank** | 4 difficulty tiers (Easy → Expert) covering diverse Python logic errors. |
| **Production Ready** | Multi-stage Docker optimization and CI/CD automated regression. |

---

## 🚀 Deployment & Configuration

### 1. Environment Variables
Configure the environment using these variables:

| Variable | Default | Description |
|---|---|---|
| `API_KEY_REQUIRED` | `false` | Enable/Disable authentication middleware. |
| `API_KEY` | `""` | Secret key for agent authentication. |
| `RATE_LIMIT_PER_MINUTE`| `60` | Max requests per minute per user/IP. |
| `MAX_STEPS_OVERRIDE` | `0` | Override task default max step limit. |
| `LOG_LEVEL` | `info` | Logging verbosity (debug, info, warning, error). |

### 2. Run with Docker (Recommended)
```bash
docker build -t openenv-prod .
docker run -p 8000:8000 \
  -e API_KEY_REQUIRED=true \
  -e API_KEY=yoursecretkey \
  openenv-prod
```

### 3. Run Locally
```bash
# Install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -e .

# Start server
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

---

## 🧪 Testing & Verification

Comprehensive testing is built into the core.

### Unit Tests (Grader Logic)
Verifies the mathematical and logical correctness of the AST-aware scoring engine.
```bash
PYTHONPATH=. pytest tests/
```

### Smoke Test (E2E)
Runs a rule-based agent through a full episode sequence in `--offline` mode to verify tool stability.
```bash
python smoke_test.py --offline
```

---

## 📊 Scoring Architecture

The grader evaluates on a normalized 0-1 scale across four dimensions:
1. **Bug Detection (40%)**: Identification of actual bug line-bounds.
2. **Fix Quality (35%)**: Logical AST-equivalence of proposed patches.
3. **False Positive Rate (15%)**: Precision penalty for hallucinated reports.
4. **Review Completeness (10%)**: Coverage of the total bug manifest.

---

## 🏗️ Technical Deep Dive

### Security
The environment uses a dual-layer defense:
- **Authentication**: All endpoints (except `/health`) require strict API key validation.
- **Concurrency Bounds**: The Docker entrypoint uses `--limit-concurrency 50` to prevent memory exhaustion from parallel session bursts.

### Observability
All tool interactions and grading events are recorded in a centralized structured log. Background tasks periodically prune inactive rate-limit buckets to ensure optimal memory utilization over long runtimes.

---

## 📝 License

MIT License. Built for the Meta OpenEnv x Scaler Scholar Hackathon.
