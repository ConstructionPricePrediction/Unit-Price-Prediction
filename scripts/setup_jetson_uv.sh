#!/usr/bin/env bash
set -euo pipefail

jetson_release=/etc/nv_tegra_release
jetson_model=/proc/device-tree/model

if [[ ! -r "${jetson_release}" ]]; then
    echo "This setup script must be run on an NVIDIA Jetson host." >&2
    exit 1
fi

if ! grep -q 'R35 (release), REVISION: 4.1' "${jetson_release}"; then
    echo "Warning: this project was tested on L4T R35.4.1; detected:" >&2
    head -n 1 "${jetson_release}" >&2
fi

if command -v nvcc >/dev/null 2>&1; then
    nvcc_path=$(command -v nvcc)
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    nvcc_path=/usr/local/cuda/bin/nvcc
elif [[ -x /usr/local/cuda-11.4/bin/nvcc ]]; then
    nvcc_path=/usr/local/cuda-11.4/bin/nvcc
else
    echo "nvcc was not found in PATH or the standard JetPack CUDA locations." >&2
    echo "Install it with: sudo apt update && sudo apt install cuda-toolkit-11-4" >&2
    exit 1
fi

if [[ -n "${JETSON_CUDA_ARCH:-}" ]]; then
    cuda_arch=${JETSON_CUDA_ARCH}
elif [[ -r "${jetson_model}" ]]; then
    model_name=$(tr -d '\0' < "${jetson_model}")
    case "${model_name}" in
        *Orin*) cuda_arch=87 ;;
        *Xavier*) cuda_arch=72 ;;
        *)
            echo "Cannot infer the CUDA architecture from model: ${model_name}" >&2
            echo "Set JETSON_CUDA_ARCH (for example, 87 for Orin or 72 for Xavier)." >&2
            exit 1
            ;;
    esac
else
    echo "Cannot read ${jetson_model}; set JETSON_CUDA_ARCH explicitly." >&2
    exit 1
fi

build_jobs=$(nproc)
if (( build_jobs > 8 )); then
    build_jobs=8
fi

export CMAKE_ARGS="-DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=${cuda_arch} -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF"
export CUDACXX=${nvcc_path}
export PATH="$(dirname "${nvcc_path}"):${PATH}"
export CMAKE_BUILD_PARALLEL_LEVEL=${build_jobs}
export FORCE_CMAKE=1

echo "Building llama-cpp-python with CUDA sm_${cuda_arch} using ${build_jobs} CPU jobs..."
uv sync \
    --frozen \
    --no-binary-package llama-cpp-python \
    --reinstall-package llama-cpp-python

uv run python -c \
    "from llama_cpp import llama_cpp; assert llama_cpp.llama_supports_gpu_offload(), 'CUDA backend unavailable'; print('llama.cpp CUDA GPU offload: enabled')"

echo "Setup complete. Start with: uv run python -m orchestrator.api"
