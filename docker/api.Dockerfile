# syntax=docker/dockerfile:1.7

FROM python:3.11-slim-bookworm AS dependencies

RUN apt-get update \
    && apt-get install --no-install-recommends -y build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project


FROM python:3.11-slim-bookworm AS runtime

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home --shell /usr/sbin/nologin app

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/huggingface \
    HF_HUB_OFFLINE=1 \
    LLM_MODEL_PATH=/opt/models/gemma-3n-E2B-it-Q8_0.gguf \
    LLM_CONTEXT_SIZE=4096 \
    LLM_BATCH_SIZE=1024 \
    LLM_UBATCH_SIZE=1024 \
    LLM_THREADS=4 \
    LLM_BATCH_THREADS=4 \
    PRICE_MODEL_PATH=/opt/artifacts/prediction/unit_price_model.joblib \
    PRICE_METADATA_PATH=/opt/artifacts/prediction/metadata.json \
    ITEM_UNIT_INDEX_PATH=/opt/artifacts/orchestrator/item_unit_index_v4.csv \
    MARKET_INDEX_PATH=/opt/data/market/material_cost_indexes_2020_2025.csv

WORKDIR /app

COPY --from=dependencies /opt/venv /opt/venv
COPY --chown=app:app orchestrator ./orchestrator
COPY --chown=app:app prediction ./prediction
COPY --chown=app:app models/download_model.py ./model_tools/download_model.py
COPY --chown=app:app --chmod=755 docker/api-entrypoint.sh /usr/local/bin/api-entrypoint

USER app

EXPOSE 8000

ENTRYPOINT ["api-entrypoint"]
CMD ["python", "-m", "orchestrator.api", "--host", "0.0.0.0", "--port", "8000"]
