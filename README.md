# Construction Price Estimation

Local web application for estimating construction bid-item unit prices for TxDOT, KDOT, MnDOT, ODOT, and WSDOT. A local, Q8-quantized Gemma 3n E2B model extracts request details, and a trained price model produces the estimate.

## Required assets

```text
models/gemma-3n-E2B-it-GGUF/gemma-3n-E2B-it-Q8_0.gguf
prediction/artifacts/unit_price_model.joblib
prediction/artifacts/metadata.json
orchestrator/artifacts/item_unit_index_v4.csv
data/market/material_cost_indexes_2020_2025.csv
```

## Run locally

```bash
uv sync
uv run python models/download_model.py
uv run python -m orchestrator.api
npm --prefix frontend install
npm --prefix frontend run dev
```

Open `http://localhost:5173`. The API runs at `http://127.0.0.1:8000`.

### Run natively with `uv` on Jetson

For a Jetson running L4T R35.4.1, install the build tools once and build the
native `llama-cpp-python` dependency with CUDA enabled:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake ninja-build libgomp1 cuda-toolkit-11-4
./scripts/setup_jetson_uv.sh
```

The setup script detects Orin (`sm_87`) and Xavier (`sm_72`), limits compilation
to at most eight CPU jobs, and verifies that llama.cpp supports GPU offload.
After that one-time setup, the ordinary command uses all model layers on the GPU
and no more than eight CPU threads automatically:

```bash
uv run python -m orchestrator.api
```

Set `JETSON_CUDA_ARCH=87` (Orin) or `JETSON_CUDA_ARCH=72` (Xavier) when running
the setup script only if the board model cannot be detected. Set
`LLM_N_GPU_LAYERS`, `LLM_THREADS`, `LLM_BATCH_THREADS`, `LLM_BATCH_SIZE`, or
`LLM_UBATCH_SIZE` to override the runtime defaults. Run `sudo tegrastats` in
another terminal to confirm GPU activity.

## Run with Docker

```bash
docker compose --profile setup run --rm model-downloader
docker compose up --build
```

The API is limited to four CPU cores and 8 GB of memory by default. Override
`API_CPUS`, `API_MEMORY_LIMIT`, `LLM_THREADS`, or `LLM_CONTEXT_SIZE` in `.env`
if needed.

Open `http://localhost:8080`.

## Run with Docker on Jetson AGX Orin

The Jetson GPU image is configured for JetPack 5.1.2 / L4T R35.4.1 and is
separate from the default CPU image. Build it on the Jetson itself:

```bash
sudo apt-get update
sudo apt-get install -y nvidia-container
sudo systemctl restart docker

docker compose -f compose.yaml -f compose.jetson.yaml build api
docker compose -f compose.yaml -f compose.jetson.yaml up -d
```

The first build compiles `llama-cpp-python` from source with CUDA enabled for
the Orin GPU (`sm_87`), so it takes substantially longer than a normal image
build. Follow the API logs and confirm that all model layers are offloaded:

```bash
docker compose -f compose.yaml -f compose.jetson.yaml logs -f api
```

The startup log should mention CUDA and report that model layers were offloaded
to the GPU. A direct backend check should print `True`:

```bash
docker compose -f compose.yaml -f compose.jetson.yaml exec api \
  python -c "from llama_cpp import llama_cpp; print(llama_cpp.llama_supports_gpu_offload())"
```

Run `sudo tegrastats` in another terminal while submitting an estimate to watch
GPU and shared-memory use. Stop the Jetson deployment with:

```bash
docker compose -f compose.yaml -f compose.jetson.yaml down
```

## Data and training

Run the complete cleaning and model-building workflow from the repository root:

```bash
cd /home/lalit/ConstructionIntelligence
uv sync
uv run python cleaning/clean_datasources.py
uv run python -m prediction.export_usable_training_rows
uv run python -m prediction.train_unit_price_model
uv run python -m prediction.test_unit_price_model
```

The cleaning command processes KDOT, MnDOT, ODOT, TxDOT, and WSDOT by default.
Re-export the usable training rows after cleaning so model training does not use
an older cached dataset.

Training and evaluation write the following artifacts:

```text
prediction/artifacts/unit_price_model.joblib
prediction/artifacts/metadata.json
prediction/artifacts/metrics.json
prediction/artifacts/model_test_metrics.json
```
