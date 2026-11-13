# syntax=docker/dockerfile:1
# BharatFace-1800 Python image (library + backend).
# No model weights and no data are ever copied into this image; they are mounted.
ARG PYTHON_IMAGE=python:3.12-slim

# ---------- builder: install pinned dependencies into a virtualenv ----------
FROM ${PYTHON_IMAGE} AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build
COPY requirements.lock ./
RUN pip install -r requirements.lock
COPY pyproject.toml README.md ./
COPY src ./src
COPY backend ./backend
RUN pip install --no-deps .

# ---------- runtime: what lab, api and demo run ----------
FROM ${PYTHON_IMAGE} AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    ORT_DISABLE_TELEMETRY=1 \
    OTEL_SDK_DISABLED=true \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    BF_IN_CONTAINER=1
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
# Rootless Docker maps container root to the unprivileged host user, so files
# written to bind mounts belong to the owner. A non-root container user would
# map to a subordinate UID instead (see docs/04_DECISIONS.md, A33).
CMD ["bharatface", "info"]

# ---------- test: runtime + git (the privacy guard tests drive a real repo) ----------
FROM runtime AS test
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
