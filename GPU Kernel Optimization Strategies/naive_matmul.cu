__global__ void sgemm_naive(int M , int N, int K, const float *A, const float *B, float *C){
    const uint x = blockIdx.x * blockDim.x + threadIdx.x;  
    const uint y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if ( x < M && y <  N){
        float tmp = 0.0;
        for(int i = 0 ; i < K ; ++i){
            tmp += A[x*K+1] + B[i*N+y];
        }
        C[x*N+y] = tmp;
    }
}

