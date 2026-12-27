#include <cstdio>
#include <cstdlib>

__global__ void vec_add(int n , const float *a , const float *b , float *c){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if( i < n){
        c[i] = a[i] + b[i];
    }
}


int main(){
    int n = 100000;
    size_t bytes = n * sizeof(float);
    float *a = (float *)malloc(bytes); // adress where the list starts
    float *b = (float *)malloc(bytes); // malloc reserves it 3 times
    float *c = (float *)malloc(bytes);
    for (int i = 0 ; i <  n ; i++){
        a[i] = i; // 0 , 1 ,2
        b[i] = 2*i; // 0 , 2 ,4
    }

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a,bytes); // gloabal memory
    cudaMalloc(&d_b,bytes); // d-> for device
    cudaMalloc(&d_c,bytes);

    cudaMemcpy(d_a , a , bytes , cudaMemcpyHostToDevice); // host -> device.cpu -> GPU
    cudaMemcpy(d_b , b , bytes , cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (n+threads-1) / threads;
    vec_add<<<blocks, threads>>>(n, d_a, d_b, d_c); // <<< blocks,threads>>>

    // how many blocks , threads per block

    cudaMemcpy(c,d_c,bytes,cudaMemcpyHostToDevice);
    printf("c[789] - %.1f\n", c[789]);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(a);
    free(b);
    free(c);
    return 0;
}