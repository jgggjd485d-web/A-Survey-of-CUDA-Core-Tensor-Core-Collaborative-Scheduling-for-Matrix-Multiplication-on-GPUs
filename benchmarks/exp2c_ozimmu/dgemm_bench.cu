// Experiment 2c driver (window-matched version, 2026-10-20):
// times cublasDgemm (optionally hijacked by ozIMMU via LD_PRELOAD +
// OZIMMU_COMPUTE_MODE) and dumps C for offline accuracy checks.
//
// usage: dgemm_bench <n> <narrow|wide> <reps> <outfile.bin>
// Prints one CSV line: n,regime,ms,tflops
//
// Window-matching protocol (used by run_exp3.sh):
//   - the timed phase touches the file named by PWR_READY_FILE right before
//     the first timed GEMM and the file named by PWR_DONE_FILE right after
//     the last one, so the power sampler brackets exactly the GEMM loop;
//   - if the requested reps finish in less than MIN_SECONDS (default 5),
//     the timed phase keeps looping in chunks of <reps> until MIN_SECONDS
//     has elapsed, so slow samplers (nvidia-smi -lms 50) still collect
//     enough samples inside the window;
//   - ms is the per-GEMM time measured inside that same window.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <random>
#include <cublas_v2.h>
#include <cuda_runtime.h>

static void touch(const char* path) {
  if (!path || !path[0]) return;
  FILE* f = fopen(path, "w");
  if (f) { fputc('1', f); fclose(f); }
}

int main(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage: %s n narrow|wide reps outfile\n", argv[0]); return 1; }
  int n = atoi(argv[1]);
  bool wide = strcmp(argv[2], "wide") == 0;
  int reps = atoi(argv[3]);
  const char* outfile = argv[4];
  const char* ready_file = getenv("PWR_READY_FILE");
  const char* done_file  = getenv("PWR_DONE_FILE");
  double min_seconds = atof(getenv("MIN_SECONDS") ? getenv("MIN_SECONDS") : "5");

  size_t sz = (size_t)n * n;
  double *hA = (double*)malloc(sz * 8), *hB = (double*)malloc(sz * 8);
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  int erange = atoi(getenv("ERANGE") ? getenv("ERANGE") : "15");
  std::uniform_int_distribution<int> uexp(-erange, erange);
  std::uniform_int_distribution<int> usign(0, 1);
  for (size_t i = 0; i < sz; i++) {
    if (wide) {
      hA[i] = (usign(rng) ? 1 : -1) * u01(rng) * std::ldexp(1.0, uexp(rng));
      hB[i] = (usign(rng) ? 1 : -1) * u01(rng) * std::ldexp(1.0, uexp(rng));
    } else {
      hA[i] = u01(rng);
      hB[i] = u01(rng);
    }
  }

  double *dA, *dB, *dC;
  cudaMalloc(&dA, sz * 8); cudaMalloc(&dB, sz * 8); cudaMalloc(&dC, sz * 8);
  cudaMemcpy(dA, hA, sz * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB, sz * 8, cudaMemcpyHostToDevice);

  cublasHandle_t h;
  cublasCreate(&h);
  double alpha = 1.0, beta = 0.0;

  // warmup (outside the sampled window)
  for (int i = 0; i < 3; i++)
    cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n);
  cudaDeviceSynchronize();

  // timed phase: bracketed by the ready/done sentinels, extended to
  // MIN_SECONDS so the 50 ms power sampler sees only GEMM-loop samples
  touch(ready_file);
  auto t0 = std::chrono::high_resolution_clock::now();
  long iters = 0;
  double elapsed;
  do {
    for (int i = 0; i < reps; i++)
      cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n);
    cudaDeviceSynchronize();
    iters += reps;
    elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
  } while (elapsed < min_seconds);
  touch(done_file);
  double ms = elapsed * 1e3 / iters;
  double tflops = 2.0 * n * n * n / (ms * 1e-3) / 1e12;

  double* hC = (double*)malloc(sz * 8);
  cudaMemcpy(hC, dC, sz * 8, cudaMemcpyDeviceToHost);
  FILE* f = fopen(outfile, "wb");
  fwrite(hC, 8, sz, f);
  fclose(f);

  printf("%d,%s,%.3f,%.3f\n", n, wide ? "wide" : "narrow", ms, tflops);
  cublasDestroy(h);
  return 0;
}
