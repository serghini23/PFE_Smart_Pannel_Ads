# ── Stage 1: BUILD WHEELS ─────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /wheels

# Install build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ cmake libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir /wheels/dist -r requirements.txt

# ── Stage 2: RUNTIME ──────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Runtime OpenCV dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# Security: non-root user
RUN useradd -m -u 1001 smartads

WORKDIR /app

# Install pre-built wheels (fast, no compiler needed)
COPY --from=builder /wheels/dist /wheels/dist
COPY requirements.txt .
RUN pip install --no-cache-dir --no-index --find-links=/wheels/dist -r requirements.txt \
    && rm -rf /wheels/dist

# Copy application code
COPY detection_service.py .

# Model file is mounted at runtime via Kubernetes Secret/ConfigMap volume
# Expose Prometheus metrics port (served by prometheus_client)
EXPOSE 8001

USER smartads

ENV BACKEND_URL="http://smart-ads-backend:8080" \
    MODEL_PATH="/models/best_gender_model_v2.h5" \
    CAMERA_INDEX="0"

CMD ["python", "-u", "detection_service.py"]