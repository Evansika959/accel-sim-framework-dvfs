// overlap.cu -- GEMM (stream1) || bandwidth-bound COMM (stream2), CONCURRENTLY.
//
// GEMM  = tiled SGEMM; large N -> fills all SMs (compute-bound, HBM-light due to tiling).
// COMM  = BANDWIDTH-bound all-reduce proxy: float4 read+add+write, strided so it misses L2
//         and streams HBM. Few blocks -> few SMs, but hammers memory bandwidth. This is the
//         realistic all-reduce shape (bandwidth-bound, ~clock-insensitive), unlike an FMA
//         chain. Contention with GEMM is therefore on SMs (if GEMM fills the chip) + HBM BW.
//
// args: [gemm_N=384] [comm_blocks=16] [comm_iters=2000]

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(c) do{cudaError_t e=(c); if(e!=cudaSuccess){printf("CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
#define TILE 32

__global__ void sgemm(const float* __restrict__ A, const float* __restrict__ B,
                      float* __restrict__ C, int N) {
  __shared__ float As[TILE][TILE], Bs[TILE][TILE];
  int row = blockIdx.y*TILE + threadIdx.y, col = blockIdx.x*TILE + threadIdx.x;
  float acc = 0.f;
  for (int t = 0; t < N/TILE; ++t) {
    As[threadIdx.y][threadIdx.x] = A[row*N + t*TILE + threadIdx.x];
    Bs[threadIdx.y][threadIdx.x] = B[(t*TILE + threadIdx.y)*N + col];
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k]*Bs[k][threadIdx.x];
    __syncthreads();
  }
  C[row*N + col] = acc;
}

// BANDWIDTH-bound comm proxy: each iter = 2 HBM loads + 1 HBM store of a float4 (48 B),
// negligible arithmetic; strided index (prime step) so accesses miss L2 -> real DRAM traffic.
// int + power-of-two bitmask (NOT long/%) -> only Ampere-compatible opcodes.
__global__ void comm(float4* buf, const float4* __restrict__ src, int nmask, int iters) {
  int tid = blockIdx.x*blockDim.x + threadIdx.x;
  int idx = tid & nmask;
  for (int i = 0; i < iters; ++i) {
    float4 b = buf[idx], s = src[idx];             // 2 x 16B HBM loads
    b.x += s.x; b.y += s.y; b.z += s.z; b.w += s.w; // trivial add (not the bottleneck)
    buf[idx] = b;                                   // 16B HBM store
    idx = (idx + 1049) & nmask;                     // stride to a fresh cache line each iter
  }
}

int main(int argc, char** argv) {
  int N       = argc > 1 ? atoi(argv[1]) : 384;    // GEMM size (multiple of 32); large -> fills SMs
  int cblocks = argc > 2 ? atoi(argv[2]) : 16;     // COMM blocks (~#SMs it touches)
  int citers  = argc > 3 ? atoi(argv[3]) : 2000;   // COMM streaming iterations
  if (N % TILE) { printf("N must be multiple of %d\n", TILE); return 1; }
  int nb = (N/TILE)*(N/TILE);
  printf("overlap: GEMM N=%d (%d blocks, ~%d SMs)  ||  COMM(bw) %d blocks x %d iters\n",
         N, nb, nb, cblocks, citers);

  // GEMM buffers
  size_t gb = (size_t)N*N*sizeof(float);
  float *A,*B,*C; CK(cudaMalloc(&A,gb)); CK(cudaMalloc(&B,gb)); CK(cudaMalloc(&C,gb));
  CK(cudaMemset(A,1,gb)); CK(cudaMemset(B,1,gb));

  // COMM buffers: 4M float4 = 64 MB each (> A100 40 MB L2 -> forces HBM traffic)
  const int N4 = 4*1024*1024; int nmask = N4 - 1;
  float4 *buf,*src;
  CK(cudaMalloc(&buf, (size_t)N4*sizeof(float4)));
  CK(cudaMalloc(&src, (size_t)N4*sizeof(float4)));
  CK(cudaMemset(buf,1,(size_t)N4*sizeof(float4))); CK(cudaMemset(src,2,(size_t)N4*sizeof(float4)));

  cudaStream_t s1, s2; CK(cudaStreamCreate(&s1)); CK(cudaStreamCreate(&s2));
  dim3 blk(TILE,TILE), grd(N/TILE, N/TILE);
  sgemm<<<grd, blk, 0, s1>>>(A,B,C,N);                    // GEMM  -> stream1
  comm<<<cblocks, 256, 0, s2>>>(buf, src, nmask, citers); // BW COMM -> stream2
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  printf("done.\n");
  return 0;
}
