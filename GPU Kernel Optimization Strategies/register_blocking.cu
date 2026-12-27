
template <
    const int BM,
    const int BN,
    const int BK,
    const int TM,
    const int TN
>
__global__ void sgemm2DBlocktiling(
    int M, int N, int K,
    const float *A,
    const float *B,
    float *C
) {
    // Find which output tile this block will calculate.
    const uint cRow = blockIdx.y;
    const uint cCol = blockIdx.x;

    // Total output elements calculated by one block.
    const uint totalResultsBlocktile = BM * BN;

    // Number of threads needed in one block.
    // Each thread calculates TM * TN output elements.
    const uint numThreadsBlocktile =
        totalResultsBlocktile / (TM * TN);

    // Find which small output tile belongs to this thread.
    const int threadCol = threadIdx.x % (BN / TN);
    const int threadRow = threadIdx.x / (BN / TN);

    // Shared memory stores tiles of A and B.
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    // Move pointers to the starting position of this block's tiles.
    A += cRow * BM * K;

    // Move to the correct column tile of B.
    // BN is the tile width.
    B += cCol * BN;

    // Move to the correct output tile in C.
    C += cRow * BM * N + cCol * BN;

    // Find which part of A this thread will load.
    const uint innerRowA = threadIdx.x / BK;
    const uint innerColA = threadIdx.x % BK;
    const uint strideA = numThreadsBlocktile / BK;

    // Find which part of B this thread will load.
    const uint innerRowB = threadIdx.x / BN;
    const uint innerColB = threadIdx.x % BN;
    const uint strideB = numThreadsBlocktile / BN;

    // Store this thread's output values in registers.
    float threadResults[TM * TN] = {0.0};

    // Registers to temporarily store values from A and B.
    float regM[TM] = {0.0};
    float regN[TN] = {0.0};

    // Move through K dimension in chunks of BK.
    for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {

        // Load A tile from Global Memory into Shared Memory.
        for (uint loadOffset = 0;
             loadOffset < BM;
             loadOffset += strideA) {

            As[(innerRowA + loadOffset) * BK + innerColA] =
                A[(innerRowA + loadOffset) * K + innerColA];
        }

        // Load B tile from Global Memory into Shared Memory.
        for (uint loadOffset = 0;
             loadOffset < BK;
             loadOffset += strideB) {

            Bs[(innerRowB + loadOffset) * BN + innerColB] =
                B[(innerRowB + loadOffset) * N + innerColB];
        }

        // Wait until all threads finish loading data.
        __syncthreads();

        // Move A and B pointers to the next K tile.
        A += BK;
        B += BK * N;

        // Multiply values from shared memory.
        for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {

            // Load TM values from A into registers.
            for (uint i = 0; i < TM; ++i) {
                regM[i] =
                    As[(threadRow * TM + i) * BK + dotIdx];
            }

            // Load TN values from B into registers.
            for (uint l = 0; l < TN; ++l) {
                regN[l] =
                    Bs[dotIdx * BN + threadCol * TN + l];
            }

            // Calculate and accumulate all TM * TN results.
            for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
                for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {

                    threadResults[resIdxM * TN + resIdxN] +=
                        regM[resIdxM] * regN[resIdxN];
                }
            }
        }

        // Wait before shared memory is reused in the next iteration.
        __syncthreads();
    }

    // Write all calculated results back to Global Memory.
    for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {

            C[(threadRow * TM + resIdxM) * N +
              threadCol * TN + resIdxN] =
                threadResults[resIdxM * TN + resIdxN];
        }
    }
}
