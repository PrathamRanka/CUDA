# CUDA Matrix Multiplication: Learn, Run, Compare

This is a small CUDA learning project about **GEMM**: multiplying two matrices
on an NVIDIA GPU. In simple terms, each output number is made by multiplying
matching values from a row of A and a column of B, then adding those products:

`C[M x N] = A[M x K] x B[K x N]`

The benchmark runs the matrix math on the GPU. The CPU only prepares the input
data, starts the GPU work, checks the answer, and writes the results.
It does not have a CPU math fallback: if CUDA cannot see the NVIDIA GPU, the
benchmark stops with an error rather than silently switching devices.

Short words: a **CUDA kernel** is a small program that runs on the NVIDIA GPU.
**FP32** means the common 32-bit number format. **TFLOP/s** means trillions of
math operations per second.

## What we did

- Checked the five original CUDA examples. Several have mistakes that prevent
  them from building or producing a correct answer; we kept those files as
  learning material and did not overwrite them.
- Added separate, corrected versions of the five approaches for fair testing.
- Checked every output against NVIDIA cuBLAS, a trusted GPU math library.
- Timed GPU work with CUDA events, after warm-up, and kept memory allocation
  and data-copy times separate.
- Tested square and uneven matrix sizes, including 8192 x 8192.
- Saved real results, GPU status readings, and charts made from those results.

## Results measured on this computer

The only GPU available during the run was an **NVIDIA GeForce RTX 3050 6GB
Laptop GPU** through WSL2. These are actual measurements from that GPU, not
estimates for an RTX A6000, RTX 4090, A100, or H100. Those other GPUs were not
available.

The **speedup score** is a simple ratio: naive-kernel time divided by the
selected-kernel time for the same matrix. `1.00x` means the same speed; higher
is faster. It is not a made-up rating. Times are the median of the number of
runs shown in the table. Effective TFLOP/s is the amount of math completed per
second.

<!-- BEGIN GENERATED RESULTS -->

| Matrix (M x N x K) | Approach | Median (us) | TFLOP/s | Speedup score | Runs |
|---|---|---:|---:|---:|---:|
| 128x128x128 | naive | 36.864 | 0.11378 | 1.00x | 5 |
| 128x128x128 | coalesced | 39.232 | 0.10691 | 0.94x | 5 |
| 128x128x128 | shared | 39.936 | 0.10503 | 0.92x | 5 |
| 128x128x128 | register | 21.504 | 0.19505 | 1.71x | 5 |
| 128x128x128 | vectorized | 22.528 | 0.18618 | 1.64x | 5 |
| 256x256x256 | naive | 82.944 | 0.40454 | 1.00x | 5 |
| 256x256x256 | coalesced | 89.088 | 0.37664 | 0.93x | 5 |
| 256x256x256 | shared | 67.584 | 0.49648 | 1.23x | 5 |
| 256x256x256 | register | 34.688 | 0.96732 | 2.39x | 5 |
| 256x256x256 | vectorized | 53.248 | 0.63015 | 1.56x | 5 |
| 512x512x512 | naive | 596.992 | 0.44965 | 1.00x | 5 |
| 512x512x512 | coalesced | 807.936 | 0.33225 | 0.74x | 5 |
| 512x512x512 | shared | 454.656 | 0.59041 | 1.31x | 5 |
| 512x512x512 | register | 153.600 | 1.74763 | 3.89x | 5 |
| 512x512x512 | vectorized | 255.904 | 1.04897 | 2.33x | 5 |
| 513x257x385 | naive | 241.600 | 0.42019 | 1.00x | 5 |
| 513x257x385 | coalesced | 297.984 | 0.34068 | 0.81x | 5 |
| 513x257x385 | shared | 200.704 | 0.50581 | 1.20x | 5 |
| 513x257x385 | register | 83.968 | 1.20900 | 2.88x | 5 |
| 513x257x385 | vectorized | 263.168 | 0.38575 | 0.92x | 5 |
| 1000x777x513 | naive | 1703.936 | 0.46786 | 1.00x | 5 |
| 1000x777x513 | coalesced | 2909.184 | 0.27403 | 0.59x | 5 |
| 1000x777x513 | shared | 1353.728 | 0.58889 | 1.26x | 5 |
| 1000x777x513 | register | 380.928 | 2.09279 | 4.47x | 5 |
| 1000x777x513 | vectorized | 2779.136 | 0.28685 | 0.61x | 5 |
| 1024x1024x1024 | naive | 4604.928 | 0.46634 | 1.00x | 5 |
| 1024x1024x1024 | coalesced | 10800.128 | 0.19884 | 0.43x | 5 |
| 1024x1024x1024 | shared | 3509.152 | 0.61197 | 1.31x | 5 |
| 1024x1024x1024 | register | 869.376 | 2.47014 | 5.30x | 5 |
| 1024x1024x1024 | vectorized | 2176.000 | 0.98690 | 2.12x | 5 |
| 2048x2048x2048 | naive | 52316.032 | 0.32839 | 1.00x | 5 |
| 2048x2048x2048 | coalesced | 262582.275 | 0.06543 | 0.20x | 5 |
| 2048x2048x2048 | shared | 39288.834 | 0.43727 | 1.33x | 5 |
| 2048x2048x2048 | register | 9111.552 | 1.88550 | 5.74x | 5 |
| 2048x2048x2048 | vectorized | 165497.849 | 0.10381 | 0.32x | 5 |
| 4096x4096x4096 | naive | 316845.062 | 0.43377 | 1.00x | 5 |
| 4096x4096x4096 | coalesced | 2139154.540 | 0.06425 | 0.15x | 5 |
| 4096x4096x4096 | shared | 236617.722 | 0.58085 | 1.34x | 5 |
| 4096x4096x4096 | register | 57886.719 | 2.37427 | 5.47x | 5 |
| 4096x4096x4096 | vectorized | 2087413.570 | 0.06584 | 0.15x | 5 |
| 8192x8192x8192 | naive | 4119832.520 | 0.26688 | 1.00x | 5 |
| 8192x8192x8192 | coalesced | 17954507.800 | 0.06124 | 0.23x | 5 |
| 8192x8192x8192 | shared | 2684168.210 | 0.40963 | 1.53x | 5 |
| 8192x8192x8192 | register | 527252.502 | 2.08536 | 7.81x | 5 |
| 8192x8192x8192 | vectorized | 17321888.700 | 0.06348 | 0.24x | 5 |
<!-- END GENERATED RESULTS -->

### Charts and raw data

- [Latency chart](docs/results/performance.svg)
- [Throughput chart](docs/results/throughput.svg)
- [Speedup chart](docs/results/speedup.svg)
- [Measured results CSV](docs/results/rtx-3050.csv)
- [GPU temperature, power, clock and use readings](docs/results/rtx-3050-telemetry.csv)
- [Full measured summary](docs/results/benchmark-summary.md)
- [Register tile sweep results](docs/results/tuning/rtx-3050-tuning.csv)
- [Nsight Systems trace](docs/results/rtx-3050-systems-profile.nsys-rep)

Charts are created from the CSV only. Missing measurements are left out; no
other GPU's results are filled in or guessed.

## The five approaches

| Approach | In simple terms | Main trade-off |
|---|---|---|
| Naive | One GPU thread calculates one result number. | Easy to understand, but repeatedly reads input values. |
| Coalesced | Neighboring threads read neighboring matrix values. | Better memory access pattern; still calculates one number per thread. |
| Shared memory | Threads in a block reuse small pieces of A and B from fast shared memory. | Less repeated global-memory reading, but adds copying and synchronization. |
| Register blocking | Each thread keeps several output numbers and reuses values in registers. | More reuse, but uses more registers and may reduce GPU occupancy. |
| Vectorized | Reads and writes four neighboring FP32 values together when aligned. | Can reduce memory instruction count; does not guarantee a faster kernel. |

The benchmark uses the same inputs for every approach. The vectorized approach
uses a safe scalar path when a matrix width is not divisible by four.
You can also compare several register tile sizes with:

```bash
./benchmarks/run_benchmarks.sh --kernels naive,register,register_32x64x16_t2x4,register_64x32x16_t4x2,register_64x64x32_t4x4,register_128x64x16_t4x4,register_32x32x8_t2x2 --sizes 512x512x512,1024x1024x1024
```

## What the measurements say

The register-blocked version was fastest for every tested square size in this
RTX 3050 run. For example, it took 0.87 ms for 1024 x 1024 (5.30x faster than
naive) and 0.53 seconds for 8192 x 8192 (7.81x faster). Reusing values in
registers helped more on larger matrices.

The 16x16 shared-memory version was usually a smaller improvement; for the
128 x 128 case, its extra setup made it slower than naive. The coalesced version
was slower than naive for every tested size. The vectorized version did produce
four-value GPU load/store instructions, but was slower than naive at 2048 and
larger. Wider memory instructions alone did not make this simple kernel faster.
Nsight Compute could not read performance counters on this Windows/WSL driver,
so the exact cause of those slowdowns is not confirmed.

A small register-tile sweep compared five extra settings with the default.
Using BK=32 instead of BK=16 with a 64 x 64 output tile was about 4% faster at
both 512 and 1024 on this GPU. That is a measured result for this one laptop,
not a guarantee for other GPUs. The 16 x 16 shared-memory kernel is a teaching
example, not a production GEMM.

The Nsight Systems trace showed CUDA kernel launches, cuBLAS work, and GPU
memory copies. Its recorded kernel times include profiler overhead and are not
used in the benchmark score. The [saved trace](docs/results/rtx-3050-systems-profile.nsys-rep)
is for the 512 x 512 register kernel. Compute Sanitizer could not check memory
because this WSL2/WDDM device does not support its debugger interface. No
sanitizer pass is claimed.

The original sources are not all correct CUDA GEMMs. For example, the original
naive source adds values instead of multiplying them and reads the wrong A
element; other files have invalid syntax or do not guard matrix edges. The
benchmark uses corrected, separate implementations so that timing always
follows a successful cuBLAS correctness check. The original shared-memory,
register-blocking, and vectorized kernels also lack safe checks for partial
matrix tiles; vectorized pointer alignment is not checked. The coalescing
source has syntax errors and invalid indexing.

## How to run it

### One-click setup and run

On Ubuntu or Debian with an NVIDIA GPU, open a terminal in this folder and run:

```bash
./run-gpu-benchmark.sh
```

On Windows, double-click [`run-gpu-benchmark.bat`](run-gpu-benchmark.bat). It
starts the script in your default WSL distribution. WSL and an Ubuntu
distribution must already be installed, and the Windows NVIDIA driver must
support WSL GPU access.

The helper checks for an NVIDIA GPU, CUDA compiler, cuBLAS, C++ build tools, and
Python. If a supported Ubuntu apt source already provides missing packages, it
asks before installing them. It never installs or replaces GPU drivers. For
CUDA Toolkit installation instructions, see
[NVIDIA's official download page](https://developer.nvidia.com/cuda-downloads).
This benchmark needs a CUDA-capable NVIDIA GPU; AMD and Intel GPUs are not
supported by CUDA.

After a successful run it opens an offline dashboard with animated scores,
kernel comparisons, timings, and correctness results. Each run is saved in a
new GPU-and-time-named folder under [`docs/results/runs/`](docs/results/runs/);
it does not overwrite the checked-in RTX 3050 results.

The full suite can take a while, especially on slower GPUs. Try a small run
first:

```bash
./run-gpu-benchmark.sh --sizes 128x128x128,512x512x512 --samples 3 --no-open
```

To check or prepare dependencies without running a benchmark:

```bash
./run-gpu-benchmark.sh --setup-only
```

The benchmark kernels run on the detected NVIDIA GPU; if CUDA cannot use it,
the run stops instead of switching to CPU math. Very large shapes may be
skipped when the GPU does not have enough free memory.
On a multi-GPU computer, select one card with `CUDA_VISIBLE_DEVICES=1
./run-gpu-benchmark.sh` (or use its GPU UUID). Each run measures one GPU.

### Run the lower-level benchmark directly

Run these commands from the repository root inside Linux or WSL2 Ubuntu with a
working CUDA Toolkit, cuBLAS, and NVIDIA GPU:

```bash
./benchmarks/run_benchmarks.sh
```

Pick selected kernels, sizes, or a longer measurement:

```bash
./benchmarks/run_benchmarks.sh --kernels naive,shared,register --sizes 256x256x256,513x257x385
./benchmarks/run_benchmarks.sh --sizes 1024x1024x1024 --samples 15 --iterations 10
./benchmarks/run_benchmarks.sh --profile
./benchmarks/run_benchmarks.sh --sanitize
```

`--profile` requests Nsight Compute and Nsight Systems; `--sanitize` requests
Compute Sanitizer. They need GPU-driver support and permissions; a tool being
installed does not mean the GPU/driver supports it. See
[the benchmark method](docs/benchmark-methodology.md) for details.

## Hardware and limits

The measured setup was WSL2 Ubuntu, CUDA toolkit 13.1, driver 610.91, and an
RTX 3050 Laptop GPU with 6 GB of memory, 20 SMs, and compute capability 8.6.
SMs are the GPU's processing units. The initial driver reading showed a 30 W power
limit (60 W default) and power/thermal limits active, so this speed is not
representative of an unrestricted desktop card. The result CSV and telemetry
file record the software, GPU, power, temperature, clocks, and utilization
that were available.

WSL's NVIDIA device list showed the RTX 3050 as its only CUDA GPU. The AMD
integrated GPU shown in Task Manager was not used for the matrix calculations;
it may still handle desktop graphics.

No RTX A6000, RTX 4090, A100, or H100 could be reached from this computer. To
compare another GPU, run the same script on that GPU and save its own CSV; do
not compare guessed values. This is also why no RTX 3050-versus-A6000 speedup is
reported.

The original learning examples live in
[`General Matrix Multiplication/`](General%20Matrix%20Multiplication/). The
correct benchmark kernels and runner are in [`benchmarks/`](benchmarks/).
