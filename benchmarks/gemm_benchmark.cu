#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void cuda_check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

void cublas_check(cublasStatus_t status, const char *operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::ostringstream message;
        message << operation << " failed (cuBLAS status "
                << static_cast<int>(status) << ")";
        throw std::runtime_error(message.str());
    }
}

inline int ceil_div(int value, int divisor) {
    return (value + divisor - 1) / divisor;
}

__global__ void naive_gemm(int m, int n, int k, const float *a,
                           const float *b, float *c) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;

    float sum = 0.0f;
    for (int inner = 0; inner < k; ++inner)
        sum += a[row * k + inner] * b[inner * n + col];
    c[row * n + col] = sum;
}

__global__ void coalesced_gemm(int m, int n, int k, const float *a,
                               const float *b, float *c) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;

    float sum = 0.0f;
    for (int inner = 0; inner < k; ++inner)
        sum += a[row * k + inner] * b[inner * n + col];
    c[row * n + col] = sum;
}

template <int TILE>
__global__ void shared_gemm(int m, int n, int k, const float *a,
                            const float *b, float *c) {
    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE];
    const int row = blockIdx.y * TILE + threadIdx.y;
    const int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    for (int base = 0; base < k; base += TILE) {
        const int a_col = base + threadIdx.x;
        const int b_row = base + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;
        __syncthreads();
        for (int inner = 0; inner < TILE; ++inner)
            sum += tile_a[threadIdx.y][inner] * tile_b[inner][threadIdx.x];
        __syncthreads();
    }
    if (row < m && col < n) c[row * n + col] = sum;
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void register_blocked_gemm(int m, int n, int k, const float *a,
                                      const float *b, float *c) {
    __shared__ float tile_a[BM][BK];
    __shared__ float tile_b[BK][BN];

    constexpr int THREADS = (BM / TM) * (BN / TN);
    const int tid = threadIdx.x;
    const int thread_row = tid / (BN / TN);
    const int thread_col = tid % (BN / TN);
    const int row_base = blockIdx.y * BM + thread_row * TM;
    const int col_base = blockIdx.x * BN + thread_col * TN;
    float accum[TM][TN] = {};

    for (int k_base = 0; k_base < k; k_base += BK) {
        for (int index = tid; index < BM * BK; index += THREADS) {
            const int row = index / BK;
            const int col = index % BK;
            const int global_row = blockIdx.y * BM + row;
            const int global_col = k_base + col;
            tile_a[row][col] = (global_row < m && global_col < k)
                                   ? a[global_row * k + global_col]
                                   : 0.0f;
        }
        for (int index = tid; index < BK * BN; index += THREADS) {
            const int row = index / BN;
            const int col = index % BN;
            const int global_row = k_base + row;
            const int global_col = blockIdx.x * BN + col;
            tile_b[row][col] = (global_row < k && global_col < n)
                                   ? b[global_row * n + global_col]
                                   : 0.0f;
        }
        __syncthreads();

        for (int inner = 0; inner < BK; ++inner) {
            float reg_a[TM];
            float reg_b[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                reg_a[i] = tile_a[thread_row * TM + i][inner];
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                reg_b[j] = tile_b[inner][thread_col * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    accum[i][j] += reg_a[i] * reg_b[j];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int row = row_base + i;
            const int col = col_base + j;
            if (row < m && col < n) c[row * n + col] = accum[i][j];
        }
}

__global__ void vector4_gemm(int m, int n, int k, const float *a,
                             const float *b, float *c) {
    constexpr int OUTPUTS_PER_THREAD = 4;
    const int row = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * OUTPUTS_PER_THREAD;
    if (row >= m || col + 3 >= n) return;

    float accum0 = 0.0f, accum1 = 0.0f, accum2 = 0.0f, accum3 = 0.0f;
    for (int inner = 0; inner < k; ++inner) {
        const float av = a[row * k + inner];
        const float4 bv =
            reinterpret_cast<const float4 *>(b + inner * n + col)[0];
        accum0 += av * bv.x;
        accum1 += av * bv.y;
        accum2 += av * bv.z;
        accum3 += av * bv.w;
    }
    float4 result = make_float4(accum0, accum1, accum2, accum3);
    reinterpret_cast<float4 *>(c + row * n + col)[0] = result;
}

__global__ void vector_tail_gemm(int m, int n, int k, const float *a,
                                 const float *b, float *c) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = index / n;
    const int col = index - row * n;
    if (row >= m) return;
    float sum = 0.0f;
    for (int inner = 0; inner < k; ++inner)
        sum += a[row * k + inner] * b[inner * n + col];
    c[index] = sum;
}

struct Shape {
    int m;
    int n;
    int k;
};

struct Options {
    std::string output = "results.csv";
    std::vector<std::string> kernels = {
        "naive", "coalesced", "shared", "register", "vectorized"};
    std::vector<Shape> shapes;
    int samples = 5;
    int iterations = 1;
    int warmup = 2;
};

Shape parse_shape(const std::string &text) {
    Shape shape{};
    char x1 = 0, x2 = 0;
    std::istringstream input(text);
    if (!(input >> shape.m >> x1 >> shape.n >> x2 >> shape.k) ||
        x1 != 'x' || x2 != 'x' || shape.m <= 0 || shape.n <= 0 ||
        shape.k <= 0 || input.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("invalid shape '" + text +
                                 "'; expected MxNxK");
    return shape;
}

std::vector<std::string> split(const std::string &text, char delimiter) {
    std::vector<std::string> parts;
    std::istringstream input(text);
    std::string part;
    while (std::getline(input, part, delimiter))
        if (!part.empty()) parts.push_back(part);
    return parts;
}

Options parse_options(int argc, char **argv) {
    Options options;
    if (const char *value = std::getenv("GEMM_BENCH_OUTPUT"))
        options.output = value;
    if (const char *value = std::getenv("GEMM_BENCH_KERNELS"))
        options.kernels = split(value, ',');
    if (const char *value = std::getenv("GEMM_BENCH_SIZES")) {
        for (const auto &size : split(value, ','))
            options.shapes.push_back(parse_shape(size));
    }
    if (const char *value = std::getenv("GEMM_BENCH_SAMPLES"))
        options.samples = std::stoi(value);
    if (const char *value = std::getenv("GEMM_BENCH_ITERATIONS"))
        options.iterations = std::stoi(value);
    if (const char *value = std::getenv("GEMM_BENCH_WARMUP"))
        options.warmup = std::stoi(value);
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[i];
        };
        if (arg == "--output") options.output = value();
        else if (arg == "--kernels") options.kernels = split(value(), ',');
        else if (arg == "--sizes") {
            for (const auto &size : split(value(), ','))
                options.shapes.push_back(parse_shape(size));
        } else if (arg == "--samples") options.samples = std::stoi(value());
        else if (arg == "--iterations") options.iterations = std::stoi(value());
        else if (arg == "--warmup") options.warmup = std::stoi(value());
        else if (arg == "--help") {
            std::cout << "Usage: gemm_benchmark [--output file.csv] "
                         "[--kernels naive,coalesced,shared,register,vectorized] "
                         "(register tile sweeps: register_32x64x16_t2x4, "
                         "register_64x32x16_t4x2, "
                         "register_64x64x32_t4x4, "
                         "register_128x64x16_t4x4, "
                         "register_32x32x8_t2x2) "
                         "[--sizes MxNxK,...] [--samples N] "
                         "[--iterations N] [--warmup N]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    if (options.shapes.empty()) {
        for (int size : {128, 256, 512, 1024, 2048, 4096, 8192})
            options.shapes.push_back({size, size, size});
        options.shapes.push_back({513, 257, 385});
        options.shapes.push_back({1000, 777, 513});
    }
    if (options.samples < 1 || options.iterations < 1 || options.warmup < 0)
        throw std::runtime_error("samples/iterations must be positive and warmup nonnegative");
    const std::vector<std::string> valid = {
        "naive", "coalesced", "shared", "register", "vectorized",
        "register_32x64x16_t2x4", "register_64x32x16_t4x2",
        "register_64x64x32_t4x4", "register_128x64x16_t4x4",
        "register_32x32x8_t2x2"};
    for (const auto &kernel : options.kernels)
        if (std::find(valid.begin(), valid.end(), kernel) == valid.end())
            throw std::runtime_error("unknown kernel: " + kernel);
    return options;
}

void launch(const std::string &name, const Shape &s, const float *a,
            const float *b, float *c) {
    if (name == "naive") {
        dim3 block(16, 16);
        dim3 grid(ceil_div(s.n, 16), ceil_div(s.m, 16));
        naive_gemm<<<grid, block>>>(s.m, s.n, s.k, a, b, c);
    } else if (name == "coalesced") {
        constexpr int threads = 256;
        dim3 grid(ceil_div(s.n, threads), s.m);
        coalesced_gemm<<<grid, threads>>>(
            s.m, s.n, s.k, a, b, c);
    } else if (name == "shared") {
        constexpr int tile = 16;
        dim3 block(tile, tile);
        dim3 grid(ceil_div(s.n, tile), ceil_div(s.m, tile));
        shared_gemm<tile><<<grid, block>>>(s.m, s.n, s.k, a, b, c);
    } else if (name == "register" || name == "register_64x64x16_t4x4") {
        constexpr int bm = 64, bn = 64, bk = 16, tm = 4, tn = 4;
        constexpr int threads = (bm / tm) * (bn / tn);
        dim3 grid(ceil_div(s.n, bn), ceil_div(s.m, bm));
        register_blocked_gemm<bm, bn, bk, tm, tn><<<grid, threads>>>(
            s.m, s.n, s.k, a, b, c);
    } else if (name == "register_32x64x16_t2x4") {
        constexpr int bm = 32, bn = 64, bk = 16, tm = 2, tn = 4;
        constexpr int threads = (bm / tm) * (bn / tn);
        dim3 grid(ceil_div(s.n, bn), ceil_div(s.m, bm));
        register_blocked_gemm<bm, bn, bk, tm, tn><<<grid, threads>>>(
            s.m, s.n, s.k, a, b, c);
    } else if (name == "register_64x32x16_t4x2") {
        constexpr int bm = 64, bn = 32, bk = 16, tm = 4, tn = 2;
        constexpr int threads = (bm / tm) * (bn / tn);
        dim3 grid(ceil_div(s.n, bn), ceil_div(s.m, bm));
        register_blocked_gemm<bm, bn, bk, tm, tn><<<grid, threads>>>(
            s.m, s.n, s.k, a, b, c);
    } else if (name == "register_64x64x32_t4x4") {
        constexpr int bm = 64, bn = 64, bk = 32, tm = 4, tn = 4;
        constexpr int threads = (bm / tm) * (bn / tn);
        dim3 grid(ceil_div(s.n, bn), ceil_div(s.m, bm));
        register_blocked_gemm<bm, bn, bk, tm, tn><<<grid, threads>>>(
            s.m, s.n, s.k, a, b, c);
    } else if (name == "register_128x64x16_t4x4") {
        constexpr int bm = 128, bn = 64, bk = 16, tm = 4, tn = 4;
        constexpr int threads = (bm / tm) * (bn / tn);
        dim3 grid(ceil_div(s.n, bn), ceil_div(s.m, bm));
        register_blocked_gemm<bm, bn, bk, tm, tn><<<grid, threads>>>(
            s.m, s.n, s.k, a, b, c);
    } else if (name == "register_32x32x8_t2x2") {
        constexpr int bm = 32, bn = 32, bk = 8, tm = 2, tn = 2;
        constexpr int threads = (bm / tm) * (bn / tn);
        dim3 grid(ceil_div(s.n, bn), ceil_div(s.m, bm));
        register_blocked_gemm<bm, bn, bk, tm, tn><<<grid, threads>>>(
            s.m, s.n, s.k, a, b, c);
    } else if (name == "vectorized") {
        constexpr int threads = 256;
        if (s.n % 4 == 0) {
            dim3 grid(ceil_div(s.n, threads * 4), s.m);
            vector4_gemm<<<grid, threads>>>(s.m, s.n, s.k, a, b, c);
        } else {
            vector_tail_gemm<<<ceil_div(s.m * s.n, threads), threads>>>(
                s.m, s.n, s.k, a, b, c);
        }
    }
    cuda_check(cudaGetLastError(), "kernel launch");
}

struct Statistics {
    double median;
    double mean;
    double minimum;
    double standard_deviation;
};

Statistics summarize(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const double mean =
        std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    double variance = 0.0;
    for (double sample : samples) variance += (sample - mean) * (sample - mean);
    variance /= samples.size();
    const size_t middle = samples.size() / 2;
    const double median = samples.size() % 2
                              ? samples[middle]
                              : (samples[middle - 1] + samples[middle]) / 2.0;
    return {median, mean, samples.front(), std::sqrt(variance)};
}

struct ErrorMetrics {
    double max_absolute;
    double rms;
    double max_relative;
};

struct KernelMeasurement {
    std::string name;
    ErrorMetrics errors;
    std::vector<double> samples;
};

ErrorMetrics compare(const std::vector<float> &actual,
                     const std::vector<float> &expected) {
    double max_absolute = 0.0, max_relative = 0.0, sum_squares = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double difference =
            std::abs(static_cast<double>(actual[i]) - expected[i]);
        max_absolute = std::max(max_absolute, difference);
        max_relative = std::max(
            max_relative,
            difference / std::max(std::abs(static_cast<double>(expected[i])), 1e-6));
        sum_squares += difference * difference;
    }
    return {max_absolute, std::sqrt(sum_squares / actual.size()), max_relative};
}

std::string csv_quote(const std::string &value) {
    std::string escaped = "\"";
    for (char ch : value) {
        if (ch == '"') escaped += '"';
        escaped += ch;
    }
    return escaped + '"';
}

int run(const Options &options) {
    int device = 0;
    cuda_check(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    cuda_check(cudaGetDeviceProperties(&properties, device),
               "cudaGetDeviceProperties");
    int driver_version = 0, runtime_version = 0;
    cuda_check(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");
    cuda_check(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");

    std::ofstream output(options.output, std::ios::out | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot open output file: " + options.output);
    output << "gpu,cuda_runtime_version,driver_api_version,compute_capability,"
              "sm_count,shape_m,shape_n,shape_k,kernel,block_config,"
              "median_us,mean_us,min_us,stddev_us,samples,launches_per_sample,"
              "gflops,tflops,speedup_vs_naive,improvement_vs_previous_pct,"
              "max_abs_error,rms_error,max_rel_error,correct,allocation_ms,"
              "h2d_ms,working_set_bytes,free_device_bytes,total_device_bytes\n";
    output << std::setprecision(9);

    cublasHandle_t handle{};
    cublas_check(cublasCreate(&handle), "cublasCreate");
    std::mt19937 generator(20250308);
    std::mt19937 order_generator(20250309);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

    for (const Shape &shape : options.shapes) {
        const size_t a_count = static_cast<size_t>(shape.m) * shape.k;
        const size_t b_count = static_cast<size_t>(shape.k) * shape.n;
        const size_t c_count = static_cast<size_t>(shape.m) * shape.n;
        const size_t working_set = (a_count + b_count + 2 * c_count) * sizeof(float);
        size_t available_before = 0, total_before = 0;
        cuda_check(cudaMemGetInfo(&available_before, &total_before),
                   "cudaMemGetInfo(before allocation)");
        if (working_set > available_before - available_before / 5) {
            std::cerr << "SKIP " << shape.m << 'x' << shape.n << 'x' << shape.k
                      << ": device working set exceeds available memory with 20% headroom\n";
            continue;
        }
        std::vector<float> host_a(a_count), host_b(b_count);
        std::vector<float> reference(c_count), actual(c_count);
        for (float &value : host_a) value = distribution(generator);
        for (float &value : host_b) value = distribution(generator);

        const auto allocation_start = std::chrono::steady_clock::now();
        float *device_a = nullptr, *device_b = nullptr;
        float *device_c = nullptr, *device_reference = nullptr;
        cuda_check(cudaMalloc(&device_a, a_count * sizeof(float)), "cudaMalloc(A)");
        cuda_check(cudaMalloc(&device_b, b_count * sizeof(float)), "cudaMalloc(B)");
        cuda_check(cudaMalloc(&device_c, c_count * sizeof(float)), "cudaMalloc(C)");
        cuda_check(cudaMalloc(&device_reference, c_count * sizeof(float)),
                   "cudaMalloc(reference)");
        const double allocation_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() -
                                         allocation_start)
                                         .count();

        cudaEvent_t transfer_start{}, transfer_end{};
        cuda_check(cudaEventCreate(&transfer_start), "cudaEventCreate");
        cuda_check(cudaEventCreate(&transfer_end), "cudaEventCreate");
        cuda_check(cudaEventRecord(transfer_start), "cudaEventRecord(H2D start)");
        cuda_check(cudaMemcpy(device_a, host_a.data(), a_count * sizeof(float),
                              cudaMemcpyHostToDevice), "copy A to device");
        cuda_check(cudaMemcpy(device_b, host_b.data(), b_count * sizeof(float),
                              cudaMemcpyHostToDevice), "copy B to device");
        cuda_check(cudaEventRecord(transfer_end), "cudaEventRecord(H2D end)");
        cuda_check(cudaEventSynchronize(transfer_end), "synchronize H2D");
        float h2d_ms = 0.0f;
        cuda_check(cudaEventElapsedTime(&h2d_ms, transfer_start, transfer_end),
                   "cudaEventElapsedTime(H2D)");

        const float alpha = 1.0f, beta = 0.0f;
        cublas_check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 shape.n, shape.m, shape.k, &alpha, device_b,
                                 shape.n, device_a, shape.k, &beta,
                                 device_reference, shape.n),
                     "cuBLAS SGEMM");
        cuda_check(cudaDeviceSynchronize(), "synchronize cuBLAS reference");
        cuda_check(cudaMemcpy(reference.data(), device_reference,
                              c_count * sizeof(float), cudaMemcpyDeviceToHost),
                   "copy reference to host");

        size_t free_bytes = 0, total_bytes = 0;
        cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
        std::vector<KernelMeasurement> measurements;
        measurements.reserve(options.kernels.size());

        for (const std::string &kernel : options.kernels) {
            for (int i = 0; i < options.warmup; ++i)
                launch(kernel, shape, device_a, device_b, device_c);
            cuda_check(cudaDeviceSynchronize(), "synchronize warmup");
            cuda_check(cudaMemcpy(actual.data(), device_c, c_count * sizeof(float),
                                  cudaMemcpyDeviceToHost), "copy result to host");
            const ErrorMetrics errors = compare(actual, reference);
            const double tolerance = 2e-3 + 2e-3 * std::sqrt(shape.k);
            const bool correct =
                errors.max_absolute <= tolerance && std::isfinite(errors.rms);
            if (!correct) {
                std::ostringstream message;
                message << kernel << " failed cuBLAS validation for "
                        << shape.m << 'x' << shape.n << 'x' << shape.k
                        << " (max abs error " << errors.max_absolute
                        << ", tolerance " << tolerance << ')';
                throw std::runtime_error(message.str());
            }
            measurements.push_back({kernel, errors, {}});
            measurements.back().samples.reserve(options.samples);
        }

        cudaEvent_t start{}, end{};
        cuda_check(cudaEventCreate(&start), "cudaEventCreate(start)");
        cuda_check(cudaEventCreate(&end), "cudaEventCreate(end)");
        std::vector<size_t> execution_order(measurements.size());
        std::iota(execution_order.begin(), execution_order.end(), 0);
        for (int sample = 0; sample < options.samples; ++sample) {
            std::shuffle(execution_order.begin(), execution_order.end(),
                         order_generator);
            for (size_t measurement_index : execution_order) {
                const std::string &kernel = measurements[measurement_index].name;
                cuda_check(cudaEventRecord(start), "cudaEventRecord(start)");
                for (int iteration = 0; iteration < options.iterations; ++iteration)
                    launch(kernel, shape, device_a, device_b, device_c);
                cuda_check(cudaEventRecord(end), "cudaEventRecord(end)");
                cuda_check(cudaEventSynchronize(end), "synchronize timed kernel");
                float elapsed_ms = 0.0f;
                cuda_check(cudaEventElapsedTime(&elapsed_ms, start, end),
                           "cudaEventElapsedTime(kernel)");
                measurements[measurement_index].samples.push_back(
                    static_cast<double>(elapsed_ms) * 1000.0 / options.iterations);
            }
        }
        cuda_check(cudaEventDestroy(start), "cudaEventDestroy(start)");
        cuda_check(cudaEventDestroy(end), "cudaEventDestroy(end)");

        double naive_median = 0.0;
        for (const KernelMeasurement &measurement : measurements)
            if (measurement.name == "naive")
                naive_median = summarize(measurement.samples).median;
        double previous_median = 0.0;
        bool has_previous = false;
        for (const std::string &kernel : options.kernels) {
            const auto found = std::find_if(
                measurements.begin(), measurements.end(),
                [&](const KernelMeasurement &measurement) {
                    return measurement.name == kernel;
                });
            const Statistics statistics = summarize(found->samples);
            const double flops =
                2.0 * shape.m * static_cast<double>(shape.n) * shape.k;
            const double gflops = flops / (statistics.median * 1e3);
            double speedup = 0.0, improvement = 0.0;
            const bool has_speedup = naive_median > 0.0;
            const bool has_improvement = has_speedup && has_previous;
            if (has_speedup)
                speedup = naive_median / statistics.median;
            if (has_improvement)
                improvement = (previous_median - statistics.median) /
                              previous_median * 100.0;
            if (has_speedup) {
                previous_median = statistics.median;
                has_previous = true;
            }
            const std::string config =
                kernel == "naive" ? "16x16;256 threads" :
                kernel == "coalesced" ? "1D;256 threads" :
                kernel == "shared" ? "tile=16;16x16 threads" :
                (kernel == "register" ||
                 kernel == "register_64x64x16_t4x4")
                    ? "BM=64,BN=64,BK=16,TM=4,TN=4;256 threads" :
                kernel == "register_32x64x16_t2x4"
                    ? "BM=32,BN=64,BK=16,TM=2,TN=4;256 threads" :
                kernel == "register_64x32x16_t4x2"
                    ? "BM=64,BN=32,BK=16,TM=4,TN=2;256 threads" :
                kernel == "register_64x64x32_t4x4"
                    ? "BM=64,BN=64,BK=32,TM=4,TN=4;256 threads" :
                kernel == "register_128x64x16_t4x4"
                    ? "BM=128,BN=64,BK=16,TM=4,TN=4;512 threads" :
                kernel == "register_32x32x8_t2x2"
                    ? "BM=32,BN=32,BK=8,TM=2,TN=2;256 threads" :
                (shape.n % 4 == 0 ? "float4;256 threads" : "scalar tail;256 threads");
            output << csv_quote(properties.name) << ',' << runtime_version << ','
                   << driver_version << ',' << properties.major << '.'
                   << properties.minor << ',' << properties.multiProcessorCount
                   << ',' << shape.m << ',' << shape.n << ',' << shape.k << ','
                   << kernel << ',' << csv_quote(config) << ','
                   << statistics.median << ',' << statistics.mean << ','
                   << statistics.minimum << ',' << statistics.standard_deviation
                   << ',' << options.samples << ',' << options.iterations << ','
                   << gflops << ',' << gflops / 1000.0 << ',';
            if (has_speedup) output << speedup;
            output << ',';
            if (has_improvement) output << improvement;
            output << ',' << found->errors.max_absolute << ','
                   << found->errors.rms << ',' << found->errors.max_relative << ','
                   << true
                   << ',' << allocation_ms << ',' << h2d_ms << ',' << working_set
                   << ',' << free_bytes << ',' << total_bytes << '\n';
            output.flush();
            std::cout << properties.name << ' ' << shape.m << 'x' << shape.n
                      << 'x' << shape.k << ' ' << kernel << ": median "
                      << statistics.median << " us, " << gflops / 1000.0
                      << " TFLOP/s, max error " << found->errors.max_absolute << '\n';
        }
        cuda_check(cudaEventDestroy(transfer_start), "cudaEventDestroy(H2D start)");
        cuda_check(cudaEventDestroy(transfer_end), "cudaEventDestroy(H2D end)");
        cuda_check(cudaFree(device_a), "cudaFree(A)");
        cuda_check(cudaFree(device_b), "cudaFree(B)");
        cuda_check(cudaFree(device_c), "cudaFree(C)");
        cuda_check(cudaFree(device_reference), "cudaFree(reference)");
    }
    cublas_check(cublasDestroy(handle), "cublasDestroy");
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        return run(parse_options(argc, argv));
    } catch (const std::exception &error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
