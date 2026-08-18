# syntax=docker/dockerfile:1.7

# This image must match the Jetson host's L4T release. R35.4.1 corresponds to
# JetPack 5.1.2 and provides the CUDA 11.4 compiler and runtime for ARM64.
ARG JETPACK_IMAGE=nvcr.io/nvidia/l4t-jetpack:r35.4.1

FROM ${JETPACK_IMAGE} AS dependencies

RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        build-essential \
        ca-certificates \
        cmake \
        libgomp1 \
        ninja-build \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_PYTHON_PREFERENCE=only-managed \
    CMAKE_ARGS="-DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=87 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF" \
    CUDACXX=/usr/local/cuda/bin/nvcc \
    FORCE_CMAKE=1

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv python install 3.11 \
    && uv sync --python 3.11 --frozen --no-dev --no-install-project


FROM ${JETPACK_IMAGE} AS runtime

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home --shell /usr/sbin/nologin app \
    && usermod --append --groups video app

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
    LLM_THREADS=8 \
    LLM_BATCH_THREADS=8 \
    LLM_N_GPU_LAYERS=-1 \
    PRICE_MODEL_PATH=/opt/artifacts/prediction/unit_price_model.joblib \
    PRICE_METADATA_PATH=/opt/artifacts/prediction/metadata.json \
    ITEM_UNIT_INDEX_PATH=/opt/artifacts/orchestrator/item_unit_index_v4.csv \
    MARKET_INDEX_PATH=/opt/data/market/material_cost_indexes_2020_2025.csv

WORKDIR /app

COPY --from=dependencies /opt/uv-python /opt/uv-python
COPY --from=dependencies /opt/venv /opt/venv
COPY --chown=app:app orchestrator ./orchestrator
COPY --chown=app:app prediction ./prediction
COPY --chown=app:app models/download_model.py ./model_tools/download_model.py
COPY --chown=app:app --chmod=755 docker/api-entrypoint.sh /usr/local/bin/api-entrypoint

USER app

EXPOSE 8000

ENTRYPOINT ["api-entrypoint"]
CMD ["python", "-m", "orchestrator.api", "--host", "0.0.0.0", "--port", "8000"]
