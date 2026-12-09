# Low-RAM, non-root Dockerfile for AWS Lightsail ($10-$20/mo, us-east-1)
#
# Build ultra-light ONNX image (~180 MB RAM, zero PyTorch):
#   binml-broker export-onnx --weights gapaware --out deploy/binml-gapaware.onnx
#   docker build --build-arg BUILD_BACKEND=onnx -f deploy/Dockerfile -t roman-binml-broker .
#
# Or build CPU PyTorch image (works immediately with bundled binml-gapaware.pt):
#   docker build --build-arg BUILD_BACKEND=torch -f deploy/Dockerfile -t roman-binml-broker .

FROM python:3.11-slim

ARG BUILD_BACKEND=torch

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    BINML_BROKER_DB=/data/roman_broker.db \
    BINML_BROKER_REPLAY_CACHE=/data/rmdc26_replay.parquet \
    BINML_BROKER_HOST=0.0.0.0 \
    BINML_BROKER_PORT=8080

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY binml ./binml
COPY pipeline/model.py ./pipeline/model.py
COPY pipeline/__init__.py ./pipeline/__init__.py
COPY broker ./broker
COPY deploy /app/deploy

RUN pip install --upgrade pip "setuptools>=77.0.3" wheel && \
    if [ "$BUILD_BACKEND" = "onnx" ]; then \
        pip install numpy onnxruntime fastapi uvicorn httpx duckdb pyarrow pandas; \
    else \
        pip install --index-url https://download.pytorch.org/whl/cpu torch && \
        pip install numpy fastapi uvicorn httpx duckdb pyarrow pandas; \
    fi && \
    pip install --no-deps --no-build-isolation -e . && \
    useradd -r -u 10001 -m broker && \
    mkdir -p /data && chown -R broker:broker /data /app

# When built with BUILD_BACKEND=onnx, default to the exported .onnx model so startup never imports torch
ENV BINML_BROKER_BACKEND=${BUILD_BACKEND} \
    BINML_BROKER_WEIGHTS=gapaware

RUN if [ "$BUILD_BACKEND" = "onnx" ]; then \
        printf '#!/bin/sh\nexport BINML_BROKER_BACKEND=onnx\nexport BINML_BROKER_WEIGHTS="${BINML_BROKER_WEIGHTS_ONNX:-/app/deploy/binml-gapaware.onnx}"\nexec "$@"\n' > /usr/local/bin/broker-entrypoint && \
        chmod +x /usr/local/bin/broker-entrypoint; \
    else \
        printf '#!/bin/sh\nexec "$@"\n' > /usr/local/bin/broker-entrypoint && \
        chmod +x /usr/local/bin/broker-entrypoint; \
    fi

USER broker
VOLUME ["/data"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('BINML_BROKER_PORT', '8080'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/v1/health', timeout=3)" || exit 1

ENTRYPOINT ["/usr/local/bin/broker-entrypoint"]
CMD ["binml-broker", "serve", "--host", "0.0.0.0", "--port", "8080"]
