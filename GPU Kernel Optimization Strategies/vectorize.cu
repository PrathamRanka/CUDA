
template <
    const int BM,
    const int BN,
    const int BK,
    const int TM,
    const int TN
>
__global__ void sgemmVectorize(
    int M, int N, int K,
    float *A,
    float *B,
    float *C
) {
    // Find which output tile this block will calculate.
    const uint cRow = blockIdx.y;
    const uint cCol = blockIdx.x;

    // Find which small output tile this thread will calculate.
    const int threadCol = threadIdx.x % (BN / TN);
    const int threadRow = threadIdx.x / (BN / TN);

    // Shared memory stores tiles of A and B.
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    // Move pointers to the starting position of this block's tiles.
    A += cRow * BM * K;
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;

    // Find which 4 values of A this thread will load.
    const uint innerRowA = threadIdx.x / (BK / 4);
    const uint innerColA = threadIdx.x % (BK / 4);

    // Find which 4 values of B this thread will load.
    const uint innerRowB = threadIdx.x / (BN / 4);
    const uint innerColB = threadIdx.x % (BN / 4);

    // Store this thread's output values.
    float threadResults[TM * TN] = {0.0};

    // Temporarily store values from A and B.
    float regM[TM] = {0.0};
    float regN[TN] = {0.0};

    // Process K dimension in chunks of BK.
    for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {

        // Load 4 consecutive values from A at once.
        float4 tmp =
            reinterpret_cast<float4 *>(
                &A[innerRowA * K + innerColA * 4]
            )[0];

        // Store A values in shared memory.
        // The layout is changed while storing.
        As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
        As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
        As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
        As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

        // Load 4 consecutive values from B at once.
        reinterpret_cast<float4 *>(
            &Bs[innerRowB * BN + innerColB * 4]
        )[0] =
            reinterpret_cast<float4 *>(
                &B[innerRowB * N + innerColB * 4]
            )[0];

        // Wait until all threads finish loading the tiles.
        __syncthreads();

        // Move pointers to the next K tile.
        A += BK;
        B += BK * N;

        // Multiply values from shared memory.
        for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {

            // Load TM values from A into registers.
            for (uint i = 0; i < TM; ++i) {
                regM[i] =
                    As[dotIdx * BM + threadRow * TM + i];
            }

            // Load TN values from B into registers.
            for (uint i = 0; i < TN; ++i) {
                regN[i] =
                    Bs[dotIdx * BN + threadCol * TN + i];
            }

            // Multiply and accumulate output values.
            for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
                for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
                    threadResults[resIdxM * TN + resIdxN] +=
                        regM[resIdxM] * regN[resIdxN];
                }
            }
        }

        // Make sure all threads finish using shared memory.
        __syncthreads();
    }

    // Write the calculated output values back to C.
    for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
        for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {

            // Create a vector containing 4 output values.
            float4 tmp;

            tmp.x = threadResults[resIdxM * TN + resIdxN];
            tmp.y = threadResults[resIdxM * TN + resIdxN + 1];
            tmp.z = threadResults[resIdxM * TN + resIdxN + 2];
            tmp.w = threadResults[resIdxM * TN + resIdxN + 3];

            // Find where these 4 values belong in C.
            float *out =
                &C[(threadRow * TM + resIdxM) * N +
                   threadCol * TN + resIdxN];

            // Store all 4 output values together.
            reinterpret_cast<float4 *>(out)[0] = tmp;
        }
    }
}
