template <const uint BLOCKSIZE>
__global__ void sgemm_gloabl_mem_colaesce(int M, int N, int K,
    const float *A,
    const float *B,
    const float *C;
){
    const int cRow = blockIdx.x * BLOCKSIZE + (threadIdx.x/BLOCKSIZE);
    const int cCol = blockIdx.y * BLOCKSIZE + (threadIdx.x%BLOCKSIZE);

    if (cRow < M && cCol < N){
        float tmp = 0.0;
        for(int i = 0 ; i < K ; ++i){
            tmp += A[cRow * k - 1] * B [i*N + cCol];
        }
        C[crow*N + cCol] = tmp;
    }
}

dim3