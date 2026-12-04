// Experiment 1: issue-slot sharing and the additive throughput term.
//
// Claim under test (survey Section 3): an SM sub-partition issues one
// instruction per cycle, so CUDA Core / Tensor Core cooperation cannot create
// a second peak; but when both pipes are kept busy their throughputs ADD, and
// the additive term is precision-dependent (~6% at FP16, ~50% at FP64 on A100).
//
// Method: every warp runs a fixed wall-clock budget (clock64), counting
// iterations of an unrolled body. Blocks hold mma_warps + fma_warps warps;
// the first mma_warps issue back-to-back warp-level MMA on register-resident
// fragments, the rest issue independent scalar FMA chains. Per-role FLOP/s is
// computed from per-warp iteration counts and the event-measured wall time.
//
// Two sweep modes:
//   replace: 8 warps/block, mma_warps swept 8..0 (issue-slot contention)
//   add:     mma_warps fixed at 8, extra FMA warps 0..8 (oversubscription;
//            tests whether CC throughput adds on top of a saturated TC pipe)
//
// Build: nvcc -O3 -arch=sm_80 issue_mix.cu -o issue_mix
// Run:   ./issue_mix <fp16|fp64> <mma_warps> <fma_warps> [budget_cycles] [reps]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#define BLOCKS 108          // one per SM on A100
#define MMA_UNROLL 8        // MMA instructions per counted iteration
#define FMA_UNROLL 32       // scalar FMA instructions per counted iteration

#define FP16_MMA_FLOPS ((long long)MMA_UNROLL * 16 * 8 * 16 * 2)  // m16n8k16
#define FP64_MMA_FLOPS ((long long)MMA_UNROLL * 8 * 8 * 4 * 2)    // m8n8k4
#define FMA_FLOPS ((long long)FMA_UNROLL * 32 * 2)                // 32 lanes

__device__ __forceinline__ void mma_fp16(float c[4], const unsigned a[4],
                                         const unsigned b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_fp64(double c[2], double a, double b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
      "{%0,%1}, {%2}, {%3}, {%0,%1};\n"
      : "+d"(c[0]), "+d"(c[1])
      : "d"(a), "d"(b));
}

template <typename T>
__device__ __forceinline__ T scalar_fma(T a, T b, T c);

template <> __device__ __forceinline__ float scalar_fma<float>(float a, float b, float c) {
  return fmaf(a, b, c);
}
template <> __device__ __forceinline__ double scalar_fma<double>(double a, double b, double c) {
  return fma(a, b, c);
}

template <bool USE_FP16>
__global__ void mix_kernel(unsigned long long* iters_out, void* sink_v,
                           int mma_warps, int fma_warps, long long budget) {
  int warp = threadIdx.x / 32;
  unsigned long long iters = 0;
  long long t_end = clock64() + budget;

  if (warp < mma_warps) {
    if (USE_FP16) {
      unsigned a[4], b[2];
      float c[4];
      for (int i = 0; i < 4; i++) { a[i] = threadIdx.x * 3 + i; c[i] = 0.f; }
      b[0] = threadIdx.x + 1; b[1] = threadIdx.x + 2;
      while (clock64() < t_end) {
#pragma unroll
        for (int u = 0; u < MMA_UNROLL; u++) mma_fp16(c, a, b);
        iters++;
      }
      if (c[0] == 12345.678f) ((float*)sink_v)[0] = c[1];  // keeps MMA live
    } else {
      double a = 1.0 + 1e-9 * threadIdx.x, b = 0.9999;
      double c[2] = {0.0, 0.0};
      while (clock64() < t_end) {
#pragma unroll
        for (int u = 0; u < MMA_UNROLL; u++) mma_fp64(c, a, b);
        iters++;
      }
      if (c[0] == 12345.678) ((double*)sink_v)[0] = c[1];
    }
  } else if (warp < mma_warps + fma_warps) {
    if (USE_FP16) {
      float acc[8], x = 1.0f + 1e-7f * threadIdx.x, y = 0.9999f;
#pragma unroll
      for (int i = 0; i < 8; i++) acc[i] = x + i;
      while (clock64() < t_end) {
#pragma unroll
        for (int u = 0; u < FMA_UNROLL / 8; u++)
#pragma unroll
          for (int i = 0; i < 8; i++) acc[i] = scalar_fma(acc[i], x, y);
        iters++;
      }
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) s += acc[i];
      ((float*)sink_v)[blockIdx.x * blockDim.x + threadIdx.x] = s;
    } else {
      double acc[8], x = 1.0 + 1e-9 * threadIdx.x, y = 0.9999;
#pragma unroll
      for (int i = 0; i < 8; i++) acc[i] = x + i;
      while (clock64() < t_end) {
#pragma unroll
        for (int u = 0; u < FMA_UNROLL / 8; u++)
#pragma unroll
          for (int i = 0; i < 8; i++) acc[i] = scalar_fma(acc[i], x, y);
        iters++;
      }
      double s = 0.0;
#pragma unroll
      for (int i = 0; i < 8; i++) s += acc[i];
      ((double*)sink_v)[blockIdx.x * blockDim.x + threadIdx.x] = s;
    }
  }
  iters_out[blockIdx.x * (mma_warps + fma_warps) + warp] =
      (warp < mma_warps + fma_warps) ? iters : 0;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s <fp16|fp64> <mma_warps> <fma_warps> [budget_cycles] [reps]\n", argv[0]);
    return 1;
  }
  const char* mode = argv[1];
  int mma_warps = atoi(argv[2]);
  int fma_warps = atoi(argv[3]);
  long long budget = argc > 4 ? atoll(argv[4]) : 200000000LL;  // ~140 ms at 1.4 GHz
  int reps = argc > 5 ? atoi(argv[5]) : 5;
  bool is_fp16 = strcmp(mode, "fp16") == 0;
  if (!is_fp16 && strcmp(mode, "fp64") != 0) { fprintf(stderr, "bad mode\n"); return 1; }
  int warps = mma_warps + fma_warps;
  if (warps < 1 || warps > 16) { fprintf(stderr, "warps must be in 1..16\n"); return 1; }
  int threads = warps * 32;

  unsigned long long* d_iters; void* d_sink;
  cudaMalloc(&d_iters, (size_t)BLOCKS * warps * sizeof(unsigned long long));
  cudaMalloc(&d_sink, (size_t)BLOCKS * threads * sizeof(double));
  unsigned long long* h_iters =
      (unsigned long long*)malloc((size_t)BLOCKS * warps * sizeof(unsigned long long));

  long long mma_flops_per_iter = is_fp16 ? FP16_MMA_FLOPS : FP64_MMA_FLOPS;

  for (int w = 0; w < 3; w++) {  // warmup: ramp clocks to steady state
    if (is_fp16) mix_kernel<true><<<BLOCKS, threads>>>(d_iters, d_sink, mma_warps, fma_warps, budget);
    else         mix_kernel<false><<<BLOCKS, threads>>>(d_iters, d_sink, mma_warps, fma_warps, budget);
  }
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) { fprintf(stderr, "warmup: %s\n", cudaGetErrorString(err)); return 1; }

  double best_mma = 0, best_fma = 0, best_total = 0;
  for (int r = 0; r < reps; r++) {
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    if (is_fp16) mix_kernel<true><<<BLOCKS, threads>>>(d_iters, d_sink, mma_warps, fma_warps, budget);
    else         mix_kernel<false><<<BLOCKS, threads>>>(d_iters, d_sink, mma_warps, fma_warps, budget);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    err = cudaGetLastError();
    if (err != cudaSuccess) { fprintf(stderr, "launch rep %d: %s\n", r, cudaGetErrorString(err)); return 1; }
    float ms; cudaEventElapsedTime(&ms, t0, t1);
    cudaMemcpy(h_iters, d_iters, (size_t)BLOCKS * warps * sizeof(unsigned long long),
               cudaMemcpyDeviceToHost);

    unsigned long long mma_sum = 0, fma_sum = 0;
    for (int b = 0; b < BLOCKS; b++)
      for (int w = 0; w < warps; w++) {
        if (w < mma_warps) mma_sum += h_iters[(size_t)b * warps + w];
        else               fma_sum += h_iters[(size_t)b * warps + w];
      }
    double sec = ms / 1e3;
    double mma_tf = (double)mma_sum * mma_flops_per_iter / sec / 1e12;
    double fma_tf = (double)fma_sum * FMA_FLOPS / sec / 1e12;
    if (mma_tf + fma_tf > best_total) { best_mma = mma_tf; best_fma = fma_tf; best_total = mma_tf + fma_tf; }
    fprintf(stderr, "  rep %d: mma=%.2f fma=%.2f total=%.2f ms=%.1f\n", r, mma_tf, fma_tf, mma_tf + fma_tf, ms);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
  }

  // CSV: mode,mma_warps,fma_warps,mma_tflops,fma_tflops,total_tflops
  printf("%s,%d,%d,%.2f,%.2f,%.2f\n", mode, mma_warps, fma_warps,
         best_mma, best_fma, best_total);
  cudaFree(d_iters); cudaFree(d_sink); free(h_iters);
  return 0;
}
