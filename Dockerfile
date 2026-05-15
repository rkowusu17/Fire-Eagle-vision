# ─────────────────────────────────────────────────────────────────────────────
# Rapid Response — Dockerfile
#
# Strategy: Multi-stage build
#   Stage 1 (builder) — install deps into a venv
#   Stage 2 (runtime) — copy only the venv + source, no build tools
#
# This keeps the final image as small as possible and avoids
# shipping pip, gcc, and other build toolchain into production.
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: Build ───────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /install

# System deps needed to compile some wheels (e.g. geopy, numpy)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create an isolated venv
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy & install API requirements only
COPY api/requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt


# ── Stage 2: Runtime ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# libgomp is needed at runtime by XGBoost / LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user for security
RUN useradd -m -u 1001 rapidresponse
WORKDIR /app

# Copy the venv from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application source
COPY api/       ./api/
COPY src/       ./src/
COPY Model/     ./Model/

# Copy model artifacts and required data files
COPY outputs/models/                        ./outputs/models/
COPY data/processed/neighbourhood_risk.csv  ./data/processed/neighbourhood_risk.csv
COPY data/processed/neighbourhood_risk_map.csv ./data/processed/neighbourhood_risk_map.csv

# Set ownership
RUN chown -R rapidresponse:rapidresponse /app
USER rapidresponse

# Expose API port
EXPOSE 8000

# ── Health check (Docker / Kubernetes readiness probe) ───────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# ── Entrypoint ────────────────────────────────────────────────────────────────
# Gunicorn manages workers; each worker is an async Uvicorn process.
# 2 workers is optimal for a CPU-bound RF model on a 2-vCPU instance.
CMD ["gunicorn", "api.main:app", \
     "--worker-class", "uvicorn.workers.UvicornWorker", \
     "--workers", "2", \
     "--bind", "0.0.0.0:8000", \
     "--timeout", "120", \
     "--access-logfile", "-", \
     "--error-logfile", "-"]
