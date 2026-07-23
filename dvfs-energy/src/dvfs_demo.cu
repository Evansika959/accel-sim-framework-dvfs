// dvfs_demo.cu -- tiny two-kernel workload for AccelWattch DVFS study under GPGPU-Sim.
//
// Kept deliberately small: GPGPU-Sim is a cycle-level simulator, so total dynamic
// instruction count (not wall-clock on the real GPU) sets the sim runtime.
//
//   compute_kernel : register-only FFMA loop  -> COMPUTE-bound (runtime ~ 1/core_clock)
//   memory_kernel  : streaming vector add     -> MEMORY-bound  (runtime ~ 1/dram_clock)
//
// The contrast is the whole point: lowering the SM/core clock (DVFS) barely slows a
// memory-bound kernel but linearly slows a compute-bound one -> different energy story.
//
// Args: [compute_threads] [compute_iters] [mem_elems]
//   defaults chosen for ~a few M simulated instructions (minutes in GPGPU-Sim).

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
  printf("CUDA err %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

// COMPUTE-bound: each thread hammers FFMA on registers, no global traffic in the loop.
__global__ void compute_kernel(const float* in, float* out, int iters) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  float a = in[t];
  float b = 0.5f * a + 1.0f;
  #pragma unroll 8
  for (int i = 0; i < iters; ++i) {
    a = a * b + 0.9999f;   // FFMA
    b = b * a + 0.0001f;   // FFMA (dependent chain -> can't be optimized away)
  }
  out[t] = a + b;
}

// MEMORY-bound: one add per thread, ~no arithmetic reuse -> DRAM bandwidth is the limit.
__global__ void memory_kernel(const float* x, const float* y, float* z, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) z[t] = x[t] + y[t];
}

int main(int argc, char** argv) {
  int comp_threads = argc > 1 ? atoi(argv[1]) : 4096;    // total compute threads
  int comp_iters   = argc > 2 ? atoi(argv[2]) : 512;     // FFMA loop trips
  int mem_elems    = argc > 3 ? atoi(argv[3]) : (1<<18); // 256K-element streams

  const int TPB = 256;
  int comp_blocks = (comp_threads + TPB - 1) / TPB;
  int mem_blocks  = (mem_elems   + TPB - 1) / TPB;

  printf("dvfs_demo: compute[%d threads x %d iters, %d blocks]  memory[%d elems, %d blocks]\n",
         comp_threads, comp_iters, comp_blocks, mem_elems, mem_blocks);

  // compute buffers
  float *c_in, *c_out;
  CK(cudaMalloc(&c_in,  comp_threads * sizeof(float)));
  CK(cudaMalloc(&c_out, comp_threads * sizeof(float)));
  CK(cudaMemset(c_in, 1, comp_threads * sizeof(float)));

  // memory buffers
  float *m_x, *m_y, *m_z;
  CK(cudaMalloc(&m_x, mem_elems * sizeof(float)));
  CK(cudaMalloc(&m_y, mem_elems * sizeof(float)));
  CK(cudaMalloc(&m_z, mem_elems * sizeof(float)));
  CK(cudaMemset(m_x, 1, mem_elems * sizeof(float)));
  CK(cudaMemset(m_y, 2, mem_elems * sizeof(float)));

  compute_kernel<<<comp_blocks, TPB>>>(c_in, c_out, comp_iters);
  CK(cudaGetLastError());
  memory_kernel<<<mem_blocks, TPB>>>(m_x, m_y, m_z, mem_elems);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());

  printf("done.\n");
  cudaFree(c_in); cudaFree(c_out); cudaFree(m_x); cudaFree(m_y); cudaFree(m_z);
  return 0;
}
