#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda}"
BUILD_DIR="${ROOT}/benchmarks/build"
RESULT_DIR="${ROOT}/docs/results"
RESULT_CSV="${RESULT_DIR}/rtx-3050.csv"
TELEMETRY_CSV="${RESULT_DIR}/rtx-3050-telemetry.csv"
PROFILE=0
SANITIZE=0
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
  --help               show this help
EOF
}

while (($#)); do
    case "$1" in
        --profile) PROFILE=1; shift ;;
        --sanitize) SANITIZE=1; shift ;;
        --output) BENCH_ARGS+=("$1" "$2"); shift 2 ;;
        --kernels|--sizes|--samples|--iterations|--warmup)
            BENCH_ARGS+=("$1" "$2"); shift 2 ;;
        --help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ ! -x "${CUDA_ROOT}/bin/nvcc" ]]; then
    echo "nvcc not found at ${CUDA_ROOT}/bin/nvcc (set CUDA_ROOT to your toolkit path)." >&2
    exit 1
fi
if [[ ! -f "${CUDA_ROOT}/targets/x86_64-linux/lib/libcublas.so" ]]; then
    echo "cuBLAS shared library not found under ${CUDA_ROOT}; install the CUDA toolkit/cuBLAS." >&2
    exit 1
fi

export PATH="${CUDA_ROOT}/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export LD_LIBRARY_PATH="${CUDA_ROOT}/targets/x86_64-linux/lib:${CUDA_ROOT}/lib64"
mkdir -p "${BUILD_DIR}" "${RESULT_DIR}"

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | sed 's/[[:space:]]*$//')"
if [[ -z "${GPU_NAME}" ]]; then
    echo "No NVIDIA GPU is visible to this WSL/Linux environment." >&2
    exit 1
fi
if [[ "${GPU_NAME}" == *"RTX 3050"* ]]; then
    : # The requested local result filename is specific to this GPU.
else
    RESULT_CSV="${RESULT_DIR}/benchmark-results.csv"
    TELEMETRY_CSV="${RESULT_DIR}/benchmark-telemetry.csv"
    echo "Detected ${GPU_NAME}; results will not be mislabeled as RTX 3050." >&2
fi
for arg_index in "${!BENCH_ARGS[@]}"; do
    if [[ "${BENCH_ARGS[$arg_index]}" == "--output" ]]; then
        RESULT_CSV="${BENCH_ARGS[$((arg_index + 1))]}"
    fi
done
TELEMETRY_CSV="${RESULT_CSV%.csv}-telemetry.csv"
PROFILE_PREFIX="${RESULT_CSV%.csv}"
mkdir -p "$(dirname "${RESULT_CSV}")"

echo "GPU: ${GPU_NAME}"
echo "CUDA toolkit: $(${CUDA_ROOT}/bin/nvcc --version | tail -n 1)"
echo "Driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"
echo "Compiling benchmark (compile time is not included in kernel timings)..."
"${CUDA_ROOT}/bin/nvcc" -O3 -std=c++17 -arch=native -lineinfo \
    -Xptxas=-v "${ROOT}/benchmarks/gemm_benchmark.cu" -lcublas \
    -o "${BUILD_DIR}/gemm_benchmark"

{
    echo "timestamp,gpu,driver,temperature_c,power_w,power_limit_w,sm_clock_mhz,memory_clock_mhz,gpu_utilization_pct,memory_utilization_pct"
    nvidia-smi --query-gpu=timestamp,name,driver_version,temperature.gpu,power.draw,power.limit,clocks.current.sm,clocks.current.memory,utilization.gpu,utilization.memory --format=csv,noheader,nounits |
        sed 's/, */,/g'
} > "${TELEMETRY_CSV}"

echo "Running correctness-checked benchmarks..."
"${BUILD_DIR}/gemm_benchmark" --output "${RESULT_CSV}" "${BENCH_ARGS[@]}"

nvidia-smi --query-gpu=timestamp,name,driver_version,temperature.gpu,power.draw,power.limit,clocks.current.sm,clocks.current.memory,utilization.gpu,utilization.memory --format=csv,noheader,nounits |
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
    --output-dir "$(dirname "${RESULT_CSV}")" "${REPORT_ARGS[@]}"
echo "Raw results: ${RESULT_CSV}"
echo "Telemetry:   ${TELEMETRY_CSV}"
