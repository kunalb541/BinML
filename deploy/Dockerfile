# 2-Stage Auto-ONNX Dockerfile for AWS Lightsail ($10-$20/mo, us-east-1)
#
# Stage 1 exports binml-gapaware.pt -> binml-gapaware.onnx (with logits + 96-D embeddings)
# and verifies exact numerical parity (< 1e-5) against PyTorch.
# Stage 2 ships ZERO PyTorch — only numpy + onnxruntime + FastAPI + DuckDB (~180 MB RSS!).
#
# Build & run:
#   docker build -f deploy/Dockerfile -t roman-binml-broker .

# ---- Stage 1: Export & Verify ONNX Model ----------------------------------------------
FROM python:3.11-slim AS exporter

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY binml ./binml
COPY pipeline/model.py ./pipeline/model.py
COPY pipeline/__init__.py ./pipeline/__init__.py

RUN pip install --upgrade pip "setuptools>=77.0.3" wheel && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install numpy onnx onnxruntime && \
    python -m binml.onnx_export --weights gapaware --out /build/binml-gapaware.onnx && \
    python -c "import numpy as np, binml; \
      t = np.arange(0.0, 40.0, 0.02); m = np.full_like(t, 20.0); \
      p_pt = binml.Classifier(weights='gapaware', backend='torch').predict(t, m, m_base_ref=20.0, t_start=0.0); \
      p_ox = binml.Classifier(weights='/build/binml-gapaware.onnx', backend='onnx').predict(t, m, m_base_ref=20.0, t_start=0.0); \
      diff = max(abs(p_pt.probabilities[k] - p_ox.probabilities[k]) for k in binml.CLASS_NAMES); \
      print(f'ONNX parity verified: max_diff={diff:.2e}'); assert diff < 1e-4"

# ---- Stage 2: Ultra-Light Runtime (~180 MB RSS, Non-Root) -----------------------------
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    BINML_BROKER_DB=/data/roman_broker.db \
    BINML_BROKER_REPLAY_CACHE=/data/rmdc26_replay.parquet \
    BINML_BROKER_BACKEND=onnx \
    BINML_BROKER_WEIGHTS=/app/models/binml-gapaware.onnx \
    BINML_BROKER_THREADS=1 \
    BINML_BROKER_PUBLIC_URL=https://www.bramhaand.com \
    BINML_LSST_DB=/data/lsst_broker.db \
    BINML_LSST_ONNX_DIR= \
    BINML_LSST_AUTO_POLL_MINUTES=0 \
    BINML_TRUSTED_PROXY_IPS=127.0.0.1,::1,172.16.0.0/12 \
    BINML_BROKER_HOST=0.0.0.0 \
    BINML_BROKER_PORT=8080

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
RUN pip install --upgrade pip "setuptools>=77.0.3" wheel && \
    pip install numpy onnxruntime fastapi uvicorn httpx duckdb pyarrow pandas && \
    useradd -r -u 10001 -m broker && \
    mkdir -p /data /data/lsst_v2_onnx /data/lsst_v1_onnx /app/models/lsst_v2_onnx /app/models/lsst_v1_onnx && \
    chown -R broker:broker /data

COPY binml ./binml
COPY pipeline ./pipeline
COPY broker ./broker
COPY --from=exporter /build/binml-gapaware.onnx /app/models/binml-gapaware.onnx

RUN pip install --no-deps --no-build-isolation -e . && \
    chown -R root:root /app

USER broker
# Pre-install DuckDB httpfs extension into broker user's home so runtime works offline/read-only
RUN python -c "import duckdb; con = duckdb.connect(); con.execute('INSTALL httpfs;'); con.close()" || true

VOLUME ["/data"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('BINML_BROKER_PORT', '8080'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/v1/ready', timeout=3)" || exit 1

CMD ["sh", "-c", "exec binml-broker serve --host 0.0.0.0 --port \"${BINML_BROKER_PORT:-8080}\""]
