# ═══════════════════════════════════════════════════════════════════════════════
# AI Code Review Environment — Production Dockerfile
# Multi-stage build for minimal image size and fast layer caching.
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Stage 1: Dependency Installation ─────────────────────────────────────────
FROM python:3.11-slim AS deps

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

# Install build-time system deps (for native extensions)
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc && \
    rm -rf /var/lib/apt/lists/*

# Copy only dependency files first — maximizes Docker layer cache hits.
# Dependencies change far less frequently than application code.
COPY pyproject.toml ./
COPY server/requirements.txt ./server/requirements.txt

# Install all runtime + test dependencies into a virtualenv
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r server/requirements.txt pytest

# ─── Stage 2: Production Runtime ─────────────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Install only the runtime system dependency needed for healthchecks
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid appuser --shell /bin/bash --create-home appuser

# Copy virtualenv from builder (includes all Python packages)
COPY --from=deps /opt/venv /opt/venv

# Copy application code (ordered by change frequency — least to most)
COPY openenv.yaml ./
COPY __init__.py ./
COPY models.py ./
COPY client.py ./
COPY graders/ ./graders/
COPY server/ ./server/
COPY tasks/ ./tasks/

# Copy smoke test and inference scripts
COPY smoke_test.py ./
COPY inference.py ./

# Set ownership to non-root user
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose the default Hugging Face Spaces port
EXPOSE 7860

# Health check — verifies the /health endpoint responds
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -sf http://localhost:7860/health || exit 1

# Labels for image metadata
LABEL org.opencontainers.image.title="AI Code Review Environment" \
      org.opencontainers.image.description="OpenEnv-compliant RL environment for AI code review" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.source="https://github.com/harshal2006/OpenEnv"

# Default command: run with uvicorn (single worker for state consistency, with connection limits)
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860", "--log-level", "info", "--limit-concurrency", "50"]
