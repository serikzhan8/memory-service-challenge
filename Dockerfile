FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/

RUN pip install --upgrade pip && pip install -e .

# Pre-download embedding + reranker model weights into the image so the first
# request after `docker compose up` is not penalized for cold-loading ~1.3GB
# of ONNX from the network. See README §Architecture.
RUN python -c "from fastembed import TextEmbedding; \
    TextEmbedding('BAAI/bge-large-en-v1.5')"
RUN python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; \
    TextCrossEncoder('BAAI/bge-reranker-base')" \
    || echo "Reranker pre-download skipped (will lazy-load at first /recall)"

COPY alembic.ini ./
COPY alembic/ ./alembic/
COPY scripts/ ./scripts/
# Tests + fixtures are baked in so `docker compose run app pytest tests/`
# works without bind-mounts. Adds <100KB; not worth the workflow friction.
COPY tests/ ./tests/
COPY fixtures/ ./fixtures/

ENV MEMORY_HOST=0.0.0.0 \
    MEMORY_PORT=8080

EXPOSE 8080

CMD ["bash", "scripts/start.sh"]
