#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SETUP_ONLY=0
RUN_ARGS=()

usage() {
    cat <<'EOF'
Run a GPU GEMM benchmark and open its score dashboard.

Usage: ./run-gpu-benchmark.sh [benchmark options]
  --setup-only   check/install supported Ubuntu build dependencies, then stop
  --no-open      save the dashboard without opening a browser
  --help         show benchmark options

Benchmark options like --sizes, --kernels, --samples and --iterations are
passed through to the GPU benchmark. Missing Ubuntu packages are never
installed without asking first.
EOF
}

while (($#)); do
    case "$1" in
        --setup-only) SETUP_ONLY=1; shift ;;
        --help) usage; exit 0 ;;
        *) RUN_ARGS+=("$1"); shift ;;
    esac
done

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA's GPU driver tools (nvidia-smi) are not available." >&2
    if [[ -n "${WSL_DISTRO_NAME:-}" ]]; then
        echo "Install/update the NVIDIA Windows driver with WSL support, then restart WSL." >&2
    else
        echo "Install a compatible NVIDIA driver for your operating system, then retry." >&2
    fi
    echo "This helper does not install or replace GPU drivers." >&2
    exit 1
fi

GPU_SELECTOR="${CUDA_VISIBLE_DEVICES-0}"
GPU_SELECTOR="${GPU_SELECTOR%%,*}"
GPU_SELECTOR="${GPU_SELECTOR//[[:space:]]/}"
if [[ -z "${GPU_SELECTOR}" ]]; then
    echo "CUDA_VISIBLE_DEVICES hides all GPUs. Expose an NVIDIA GPU and retry." >&2
    exit 1
fi
if ! GPU_NAME="$(nvidia-smi --id="${GPU_SELECTOR}" --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)" || [[ -z "${GPU_NAME}" ]]; then
    echo "nvidia-smi did not find a usable NVIDIA GPU. Check the driver and GPU visibility." >&2
    exit 1
fi
echo "GPU detected: ${GPU_NAME}"

MISSING_PACKAGES=()
if ! command -v c++ >/dev/null 2>&1; then
    MISSING_PACKAGES+=(build-essential)
fi
if ! command -v python3 >/dev/null 2>&1; then
    MISSING_PACKAGES+=(python3)
fi

CUDA_PATH="${CUDA_ROOT:-${CUDA_HOME:-}}"
if [[ -z "${CUDA_PATH}" ]]; then
    if [[ -x /usr/local/cuda/bin/nvcc ]]; then
        CUDA_PATH=/usr/local/cuda
    elif command -v nvcc >/dev/null 2>&1; then
        CUDA_PATH="$(dirname "$(dirname "$(command -v nvcc)")")"
    else
        CUDA_PATH="$(find /usr/local -maxdepth 1 -type d -name 'cuda-*' -print 2>/dev/null | sort -V | tail -n 1)"
    fi
fi
NVCC_FOUND=0
if [[ -n "${CUDA_PATH}" && -x "${CUDA_PATH}/bin/nvcc" ]]; then
    NVCC_FOUND=1
elif [[ -n "${CUDA_ROOT:-${CUDA_HOME:-}}" ]]; then
    echo "CUDA_ROOT/CUDA_HOME points to '${CUDA_PATH}', but bin/nvcc was not found there." >&2
    exit 1
fi

if (( ! NVCC_FOUND )); then
    CUDA_CANDIDATE=""
    if command -v apt-cache >/dev/null 2>&1; then
        CUDA_CANDIDATE="$(apt-cache policy cuda-toolkit 2>/dev/null | awk '/Candidate:/ {print $2; exit}')"
    fi
    if [[ -n "${CUDA_CANDIDATE}" && "${CUDA_CANDIDATE}" != "(none)" ]]; then
        MISSING_PACKAGES+=(cuda-toolkit)
    else
        echo "CUDA compiler nvcc is missing, and no cuda-toolkit install candidate is available from apt." >&2
        echo "Install the CUDA Toolkit (including cuBLAS) from NVIDIA's official guide, then rerun:" >&2
        echo "  https://developer.nvidia.com/cuda-downloads" >&2
        exit 1
    fi
fi

if (( NVCC_FOUND )); then
    CUBLAS_FOUND=0
    CUDA_TARGET="$(uname -m)-linux"
    SYSTEM_LIB_DIR="/usr/lib/$(uname -m)-linux-gnu"
    for candidate in "${CUDA_PATH}/targets/${CUDA_TARGET}/lib" "${CUDA_PATH}/lib64" "${SYSTEM_LIB_DIR}"; do
        if [[ -e "${candidate}/libcublas.so" ]]; then
            CUBLAS_FOUND=1
            break
        fi
    done
    if (( ! CUBLAS_FOUND )); then
        CUDA_CANDIDATE=""
        if command -v apt-cache >/dev/null 2>&1; then
            CUDA_CANDIDATE="$(apt-cache policy cuda-toolkit 2>/dev/null | awk '/Candidate:/ {print $2; exit}')"
        fi
        if [[ -n "${CUDA_CANDIDATE}" && "${CUDA_CANDIDATE}" != "(none)" ]]; then
            MISSING_PACKAGES+=(cuda-toolkit)
        else
            echo "cuBLAS was not found beside the CUDA compiler. Install the CUDA Toolkit with cuBLAS, then retry." >&2
            echo "  https://developer.nvidia.com/cuda-downloads" >&2
            exit 1
        fi
    fi
fi

if ((${#MISSING_PACKAGES[@]})); then
    if ! command -v apt-get >/dev/null 2>&1 || ! command -v sudo >/dev/null 2>&1; then
        echo "Missing required packages: ${MISSING_PACKAGES[*]}" >&2
        echo "Install them with your operating system's package manager, then retry." >&2
        exit 1
    fi
    if [[ ! -t 0 ]]; then
        echo "Missing packages: ${MISSING_PACKAGES[*]}. Rerun interactively to approve installation." >&2
        exit 1
    fi
    printf 'Install %s from the configured Ubuntu/NVIDIA apt repositories? This may download a large CUDA Toolkit. [y/N] ' "${MISSING_PACKAGES[*]}"
    read -r answer
    case "${answer}" in
        y|Y|yes|YES)
            sudo apt-get update
            sudo apt-get install -y "${MISSING_PACKAGES[@]}"
            ;;
        *)
            echo "Setup stopped. Install the packages above and rerun this script." >&2
            exit 1
            ;;
    esac
fi

if ((SETUP_ONLY)); then
    echo "Setup checks passed. Run ./run-gpu-benchmark.sh to measure this GPU."
    exit 0
fi

exec bash "${ROOT}/benchmarks/run_benchmarks.sh" "${RUN_ARGS[@]}"
