#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_ROOT="${CUDA_ROOT:-${CUDA_HOME:-}}"
BUILD_DIR="${ROOT}/benchmarks/build"
RESULT_DIR="${ROOT}/docs/results"
RESULT_CSV=""
TELEMETRY_CSV=""
PROFILE=0
SANITIZE=0
OPEN_REPORT=1
BENCH_ARGS=()

usage() {
    cat <<'EOF'
Usage: ./benchmarks/run_benchmarks.sh [options]
  --kernels LIST       comma-separated: naive,coalesced,shared,register,vectorized
  --sizes LIST         comma-separated MxNxK shapes (default: documented suite)
  --samples N          timed batches per kernel/shape (default: 5)
  --iterations N       launches per timed batch (default: 1)
  --warmup N           untimed warm-up launches (default: 2)
  --profile            request Nsight Compute and Nsight Systems profiles
  --sanitize           run Compute Sanitizer memcheck on a small correctness suite
  --output FILE        write benchmark CSV to FILE
  --no-open            create the report but do not open it
  --help               show this help
EOF
}

while (($#)); do
    case "$1" in
        --profile) PROFILE=1; shift ;;
        --sanitize) SANITIZE=1; shift ;;
        --no-open) OPEN_REPORT=0; shift ;;
        --output) BENCH_ARGS+=("$1" "$2"); shift 2 ;;
        --kernels|--sizes|--samples|--iterations|--warmup)
            BENCH_ARGS+=("$1" "$2"); shift 2 ;;
        --help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "${CUDA_ROOT}" ]]; then
    if [[ -x /usr/local/cuda/bin/nvcc ]]; then
        CUDA_ROOT=/usr/local/cuda
    elif command -v nvcc >/dev/null 2>&1; then
        CUDA_ROOT="$(dirname "$(dirname "$(command -v nvcc)")")"
    else
        CUDA_CANDIDATE="$(find /usr/local -maxdepth 1 -type d -name 'cuda-*' -print 2>/dev/null | sort -V | tail -n 1)"
        if [[ -n "${CUDA_CANDIDATE}" && -x "${CUDA_CANDIDATE}/bin/nvcc" ]]; then
            CUDA_ROOT="${CUDA_CANDIDATE}"
        fi
    fi
fi
NVCC="${CUDA_ROOT:+${CUDA_ROOT}/bin/nvcc}"
if [[ -z "${NVCC}" || ! -x "${NVCC}" ]]; then
    echo "CUDA compiler nvcc was not found. Run ./run-gpu-benchmark.sh for setup checks, or set CUDA_ROOT/CUDA_HOME." >&2
    exit 1
fi

CUDA_LIB_DIR=""
CUDA_TARGET="$(uname -m)-linux"
SYSTEM_LIB_DIR="/usr/lib/$(uname -m)-linux-gnu"
for candidate in "${CUDA_ROOT}/targets/${CUDA_TARGET}/lib" "${CUDA_ROOT}/lib64" "${SYSTEM_LIB_DIR}"; do
    if [[ -e "${candidate}/libcublas.so" ]]; then
        CUDA_LIB_DIR="${candidate}"
        break
    fi
done
if [[ -z "${CUDA_LIB_DIR}" ]]; then
    echo "cuBLAS was not found beside ${NVCC}. Install the CUDA Toolkit with cuBLAS." >&2
    exit 1
fi

export PATH="$(dirname "${NVCC}"):/usr/bin:/bin:/usr/lib/wsl/lib:${PATH:-}"
export LD_LIBRARY_PATH="${CUDA_LIB_DIR}:${CUDA_ROOT}/lib64:${LD_LIBRARY_PATH:-}"
mkdir -p "${BUILD_DIR}" "${RESULT_DIR}"

GPU_SELECTOR="${CUDA_VISIBLE_DEVICES-0}"
GPU_SELECTOR="${GPU_SELECTOR%%,*}"
GPU_SELECTOR="${GPU_SELECTOR//[[:space:]]/}"
if [[ -z "${GPU_SELECTOR}" ]]; then
    echo "CUDA_VISIBLE_DEVICES hides all GPUs; expose one NVIDIA GPU and retry." >&2
    exit 1
fi
if ! GPU_NAME="$(nvidia-smi --id="${GPU_SELECTOR}" --query-gpu=name --format=csv,noheader | head -n 1 | sed 's/[[:space:]]*$//')"; then
    echo "Could not query NVIDIA GPU '${GPU_SELECTOR}'." >&2
    exit 1
fi
if [[ -z "${GPU_NAME}" ]]; then
    echo "No NVIDIA GPU selected by CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES-0}' is visible to nvidia-smi." >&2
    exit 1
fi
GPU_SLUG="$(printf '%s' "${GPU_NAME}" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')"
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)-$$"
RESULT_CSV="${RESULT_DIR}/runs/${GPU_SLUG}-${RUN_STAMP}/results.csv"
for arg_index in "${!BENCH_ARGS[@]}"; do
    if [[ "${BENCH_ARGS[$arg_index]}" == "--output" ]]; then
        RESULT_CSV="${BENCH_ARGS[$((arg_index + 1))]}"
    fi
done
TELEMETRY_CSV="${RESULT_CSV%.csv}-telemetry.csv"
PROFILE_PREFIX="${RESULT_CSV%.csv}"
mkdir -p "$(dirname "${RESULT_CSV}")"

if ! COMPUTE_CAP="$(nvidia-smi --id="${GPU_SELECTOR}" --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:]')"; then
    echo "Could not query the CUDA capability for NVIDIA GPU '${GPU_SELECTOR}'." >&2
    exit 1
fi
if [[ ! "${COMPUTE_CAP}" =~ ^[0-9]+\.[0-9]+$ ]]; then
    echo "Could not determine the GPU's CUDA compute capability from nvidia-smi." >&2
    exit 1
fi
CUDA_ARCH="sm_${COMPUTE_CAP/./}"

echo "GPU: ${GPU_NAME}"
echo "CUDA architecture: ${CUDA_ARCH}"
echo "CUDA toolkit: $("${NVCC}" --version | tail -n 1)"
echo "Driver: $(nvidia-smi --id="${GPU_SELECTOR}" --query-gpu=driver_version --format=csv,noheader | head -n 1)"
echo "Compiling benchmark (compile time is not included in kernel timings)..."
"${NVCC}" -O3 -std=c++17 "-arch=${CUDA_ARCH}" -lineinfo \
    -Xptxas=-v "${ROOT}/benchmarks/gemm_benchmark.cu" -lcublas \
    -o "${BUILD_DIR}/gemm_benchmark"

{
    echo "timestamp,gpu,driver,temperature_c,power_w,power_limit_w,sm_clock_mhz,memory_clock_mhz,gpu_utilization_pct,memory_utilization_pct"
    nvidia-smi --id="${GPU_SELECTOR}" --query-gpu=timestamp,name,driver_version,temperature.gpu,power.draw,power.limit,clocks.current.sm,clocks.current.memory,utilization.gpu,utilization.memory --format=csv,noheader,nounits |
        sed 's/, */,/g'
} > "${TELEMETRY_CSV}"

echo "Running correctness-checked benchmarks..."
"${BUILD_DIR}/gemm_benchmark" --output "${RESULT_CSV}" "${BENCH_ARGS[@]}"

nvidia-smi --id="${GPU_SELECTOR}" --query-gpu=timestamp,name,driver_version,temperature.gpu,power.draw,power.limit,clocks.current.sm,clocks.current.memory,utilization.gpu,utilization.memory --format=csv,noheader,nounits |
    sed 's/, */,/g' >> "${TELEMETRY_CSV}"

if ((SANITIZE)); then
    if [[ -x "${CUDA_ROOT}/bin/compute-sanitizer" ]]; then
        SANITIZER_LOG="$(mktemp)"
        set +e
        "${CUDA_ROOT}/bin/compute-sanitizer" --tool memcheck \
            "${BUILD_DIR}/gemm_benchmark" \
            --output /tmp/gemm-sanitizer-smoke.csv \
            --sizes 33x35x31 --samples 1 --iterations 1 --warmup 1 \
            2>&1 | tee "${SANITIZER_LOG}"
        SANITIZER_STATUS=$?
        set -e
        if grep -qE "Failed to initialize WDDM debugger interface|Device not supported" "${SANITIZER_LOG}"; then
            echo "Compute Sanitizer is installed but unsupported by this WSL2/WDDM GPU setup; no memory-check pass is claimed." >&2
        elif ((SANITIZER_STATUS != 0)) || grep -qE "ERROR SUMMARY: [1-9][0-9]* errors" "${SANITIZER_LOG}"; then
            echo "Compute Sanitizer reported an error; inspect its output above." >&2
            rm -f "${SANITIZER_LOG}"
            exit 1
        else
            echo "Compute Sanitizer memcheck completed without reported errors."
        fi
        rm -f "${SANITIZER_LOG}"
    else
        echo "Compute Sanitizer was requested but is not installed." >&2
        exit 1
    fi
fi

if ((PROFILE)); then
    if [[ -x "${CUDA_ROOT}/bin/ncu" ]]; then
        set +e
        GEMM_BENCH_OUTPUT=/tmp/gemm-profile-smoke.csv \
        GEMM_BENCH_KERNELS=register GEMM_BENCH_SIZES=512x512x512 \
        GEMM_BENCH_SAMPLES=1 GEMM_BENCH_ITERATIONS=1 GEMM_BENCH_WARMUP=1 \
            "${CUDA_ROOT}/bin/ncu" --set basic --target-processes all \
            --force-overwrite --export "${PROFILE_PREFIX}-register-profile" \
            "${BUILD_DIR}/gemm_benchmark"
        NCU_STATUS=$?
        set -e
        if ((NCU_STATUS != 0)); then
            echo "Nsight Compute could not collect counters (exit ${NCU_STATUS}); see its error above. Continuing with Nsight Systems." >&2
        fi
    else
        echo "Nsight Compute was requested but is not installed." >&2
        exit 1
    fi
    if [[ -x "${CUDA_ROOT}/bin/nsys" ]]; then
        GEMM_BENCH_OUTPUT=/tmp/gemm-systems-smoke.csv \
        GEMM_BENCH_KERNELS=register GEMM_BENCH_SIZES=512x512x512 \
        GEMM_BENCH_SAMPLES=1 GEMM_BENCH_ITERATIONS=1 GEMM_BENCH_WARMUP=1 \
        "${CUDA_ROOT}/bin/nsys" profile --trace=cuda,cublas --sample=none \
            --stats=true --force-overwrite=true \
            --output "${PROFILE_PREFIX}-systems-profile" \
            "${BUILD_DIR}/gemm_benchmark"
    else
        echo "Nsight Systems was requested but is not installed." >&2
        exit 1
    fi
fi

REPORT_ARGS=()
if [[ "${RESULT_CSV}" == "${RESULT_DIR}/rtx-3050.csv" ]]; then
    REPORT_ARGS=(--readme "${ROOT}/README.md")
fi
python3 "${ROOT}/benchmarks/generate_report.py" "${RESULT_CSV}" \
    --output-dir "$(dirname "${RESULT_CSV}")" \
    --html "$(dirname "${RESULT_CSV}")/dashboard.html" "${REPORT_ARGS[@]}"
echo "Raw results: ${RESULT_CSV}"
echo "Telemetry:   ${TELEMETRY_CSV}"
echo "Dashboard:   $(dirname "${RESULT_CSV}")/dashboard.html"

if ((OPEN_REPORT)); then
    DASHBOARD_PATH="$(dirname "${RESULT_CSV}")/dashboard.html"
    if [[ -n "${WSL_DISTRO_NAME:-}" ]] && command -v cmd.exe >/dev/null 2>&1 && command -v wslpath >/dev/null 2>&1; then
        cmd.exe /c start "" "$(wslpath -w "${DASHBOARD_PATH}")" >/dev/null 2>&1 || \
            echo "Could not open a browser automatically; open ${DASHBOARD_PATH} manually." >&2
    elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open "${DASHBOARD_PATH}" >/dev/null 2>&1 &
    else
        echo "No desktop browser launcher found; open ${DASHBOARD_PATH} manually."
    fi
fi
