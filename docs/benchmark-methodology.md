# Benchmark Methodology

## Build and device identification

`benchmarks/run_benchmarks.sh` detects the GPU with `nvidia-smi`, verifies the
CUDA compiler and cuBLAS library, compiles the standalone harness, then runs it.
The compile uses `-O3 -std=c++17 -arch=sm_<detected capability> -lineinfo` and
`-lcublas`; compile time is outside kernel measurements. The harness records
CUDA runtime and driver API versions, compute capability, SM count, device
name, and device memory information in each CSV row.

For a new machine, `./run-gpu-benchmark.sh` checks driver visibility and
toolkit/build dependencies first. On Ubuntu/Debian, it can offer to install
missing build tools or the CUDA Toolkit from already configured apt sources.
It does not install GPU drivers or add a CUDA apt source automatically. Each
run gets a separate, GPU-named result folder and an offline HTML dashboard;
the dashboard is generated only from that run's cuBLAS-validated CSV data.

## Workload and correctness

Each shape gets deterministic pseudo-random FP32 input matrices in `[-1,1]`.
The same A and B allocations are used for cuBLAS and each implementation.
cuBLAS SGEMM computes the FP32 reference before a candidate is timed. A
candidate is copied back and checked before timing; failure stops the run
without recording a successful row. The check reports maximum absolute,
root-mean-square, and maximum relative error. The absolute acceptance bound is
`0.002 + 0.002*sqrt(K)`; this is a guard for FP32 reduction-order differences,
not an application-specific accuracy guarantee.

The default suite includes square sides 128 through 8192 plus `513x257x385`
and `1000x777x513`. All five kernels guard partial output and K tiles, so
non-multiple dimensions are valid. The vector4 kernel uses a scalar fallback
when N is not divisible by four. Device working-set bytes include A, B, the
candidate output and cuBLAS reference output. Before allocation, the harness
skips a shape when that working set would leave less than 20% free device
memory; skipped shapes have no CSV rows.

## Timing and statistics

Each kernel is warmed up (`--warmup`, default 2). CUDA events surround batches
of launches (`--iterations`, default 1); the event duration is divided by the
launch count to report per-launch kernel latency in microseconds. Five
independent timed batches are the full-suite default to keep the 8192 case
practical. Within each batch, the order of kernels is shuffled deterministically
to reduce fixed-order thermal bias; rows are written in the requested order.
CSV summaries include median, mean, minimum, and population standard deviation.
Kernel launch errors and asynchronous execution errors are surfaced through
checked runtime calls and synchronization.

Device allocation duration is measured separately with a host monotonic clock.
Input host-to-device copy duration is measured separately with CUDA events.
Neither allocation nor transfer is included in kernel latency. The copy uses
ordinary host vectors, so H2D duration is not a pinned-memory throughput
benchmark. Reference execution and D2H validation are likewise outside the
candidate's timed interval.

Throughput is `2*M*N*K / median_seconds`; CSV `gflops` uses decimal GFLOP/s and
`tflops` uses decimal TFLOP/s. Speedup is naive median divided by the candidate
median for the same shape. Improvement over the preceding selected kernel is
`(previous median - current median) / previous median * 100`. This field follows
the requested kernel order and is omitted if the naive baseline is not included.

## Operating conditions and telemetry

The runner writes pre-run and post-run `nvidia-smi` snapshots for temperature,
power draw/limit, clocks and utilization. These snapshots bound rather than
continuously sample every timed launch; they are useful for identifying gross
thermal/power changes but cannot prove stable clocks during an individual
sample. Preserve other workloads, power-mode settings, ambient temperature,
and cooling conditions when comparing runs. Record any change alongside the
results.

## Profiling and generated artifacts

Pass `--profile` to request short Nsight Compute and Nsight Systems profiles,
and `--sanitize` to run Compute Sanitizer memcheck on a non-square smoke case.
These are separate from baseline timing. Profile permissions and metric
availability depend on the GPU driver and WSL2 environment. No profiler metric
is inferred from elapsed time. PTX/SASS inspection is required before claiming
that a vectorized source expression became a vector memory instruction.

On the recorded RTX 3050 system, Nsight Systems completed and saved
`results/rtx-3050-systems-profile.nsys-rep`. Its 512 x 512 trace contains the
custom CUDA kernel and cuBLAS reference work. The trace is useful for confirming
GPU work and launch/copy activity; its instrumented timings are not the
unprofiled benchmark timings.

Nsight Compute could not access the GPU performance counters with this
Windows/WSL driver setup, so there are no measured occupancy, bandwidth,
utilization, or cache-counter claims. SASS inspection did confirm 128-bit
`LDG.E.128` and `STG.E.128` instructions in the vectorized kernel. Compute
Sanitizer could not initialize its WDDM debugger interface, so memory
sanitization remains unverified.

`benchmarks/generate_report.py` produces SVG charts and a Markdown table from
the CSV rows only. Missing kernels/shapes stay missing; it does not fill
unavailable GPU datasets with estimates.

## Reproduction and CSV schema

See [`README.md`](README.md) for commands. `--kernels`, `--sizes`, `--samples`,
`--iterations`, `--warmup` and `--output` can be selected independently. Use
shape syntax `MxNxK`; unsupported options and missing CUDA dependencies fail
explicitly.

CSV columns include device/software identity, dimensions, kernel and launch
configuration, timing distribution, effective throughput, speedups,
cuBLAS-error metrics, correctness flag, allocation/H2D duration, and working
set/device-memory values. Keep the telemetry CSV beside the benchmark CSV.
