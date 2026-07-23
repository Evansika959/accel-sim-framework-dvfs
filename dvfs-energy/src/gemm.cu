// gemm.cu -- tiled shared-memory SGEMM, a real compute-bound GEMM workload for the
// AccelWattch DVFS study. Kept small (N from argv) because GPGPU-Sim is cycle-level.
//
//   C[NxN] = A[NxN] * B[NxN]   single precision, TILE x TILE shared-memory blocking.
//
// GEMM is the canonical compute-bound kernel; under DVFS its latency should scale ~1/f
// and it should prefer to "race to idle."

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
  printf("CUDA err %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

#define TILE 32

__global__ void sgemm(const float* __restrict__ A, const float* __restrict__ B,
                      float* __restrict__ C, int N) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];
  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;
  float acc = 0.f;
  for (int t = 0; t < N / TILE; ++t) {
    As[threadIdx.y][threadIdx.x] = A[row * N + t * TILE + threadIdx.x];
    Bs[threadIdx.y][threadIdx.x] = B[(t * TILE + threadIdx.y) * N + col];
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < TILE; ++k)
      acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];   // FFMA
    __syncthreads();
  }
  C[row * N + col] = acc;
}

int main(int argc, char** argv) {
  int N = argc > 1 ? atoi(argv[1]) : 256;    // must be a multiple of TILE (32)
  if (N % TILE) { printf("N must be multiple of %d\n", TILE); return 1; }
  size_t bytes = (size_t)N * N * sizeof(float);
  printf("sgemm: N=%d  grid=(%d,%d) block=(%d,%d)  %d tiles\n",
         N, N/TILE, N/TILE, TILE, TILE, N/TILE);

  float *A, *B, *C;
  CK(cudaMalloc(&A, bytes)); CK(cudaMalloc(&B, bytes)); CK(cudaMalloc(&C, bytes));
  CK(cudaMemset(A, 1, bytes)); CK(cudaMemset(B, 1, bytes));

  dim3 block(TILE, TILE), grid(N/TILE, N/TILE);
  sgemm<<<grid, block>>>(A, B, C, N);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());

  printf("done.\n");
  cudaFree(A); cudaFree(B); cudaFree(C);
  return 0;
}
