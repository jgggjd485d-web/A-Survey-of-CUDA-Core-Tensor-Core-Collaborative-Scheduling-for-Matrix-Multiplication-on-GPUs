# Benchmarks

Controlled measurements supporting the survey's Section 3 and Section 7
claims. exp1 and exp2c ran on a single NVIDIA A100-PCIE-40GB (108 SMs,
driver 535.104.12, aarch64 Kylin V10 cluster node) with CUDA 11.6 (exp1) and
CUDA 12.1 (exp2c); exp2b ran on the same A100 model and on a GeForce RTX 4090
(see its README for toolkit versions). Unlike Table 5
of the paper (author-reported numbers), every number here is our own
measurement and is reproducible with the scripts in each directory.

## Issue-slot sharing on A100

`issue_mix.cu` runs warps for a fixed wall-clock budget issuing either
back-to-back warp-level MMA or independent scalar-FMA chains, and reports
per-role TFLOP/s from per-warp iteration counts.

The add sweep in `results_issue_mix.csv` compares eight MMA warps with
the same eight MMA warps plus eight scalar FMA warps. With FP16-input MMA
and FP32 FMA, total throughput falls from 175.6 to 143.6 TFLOP/s. With
FP64 MMA and FP64 FMA, total throughput rises from 17.2 to 17.9 TFLOP/s.
The benchmark measures throughput from per-warp loop counts and elapsed
time. It does not measure the fraction of idle issue slots.

## exp2b_spinfer — sparsity crossover of structure-split SpMM (Figure 6b)

The [matched hardware-and-shape experiment](exp2b_spinfer/cross_platform/README.md)
compares SpInfer against dense FP16 cuBLAS at nine sparsity levels and three
token counts for two weight shapes on an A100 and an RTX 4090. At the published
shape and 30% sparsity, the median speedup with split-K 7 was 1.307 on RTX 4090
and 0.957 on A100. Using split-K 4 gave 1.325 and 0.955, respectively.
The [paired measurements](exp2b_spinfer/cross_platform/comparisons_30.csv)
report both latencies and the range across repeats. The [earlier A100 square-matrix sweep](exp2b_spinfer/near30/README.md)
is retained as an independent repeat of that configuration.

The [archived sweep](exp2b_spinfer/results_spinfer_sparsity.csv) includes a
Flash-LLM comparison and has empty timing fields below 40%. The revised
sweep reruns every plotted point using the documented launch configuration
and validates both outputs in each timing pair.

## exp2c_ozimmu — integer-emulated FP64 slice crossover (Section 7, Figure 6c, Table 6)

`dgemm_bench.cu` times `cublasDgemm` (4096^3) hijacked by
[ozIMMU](https://github.com/enp1s0/ozIMMU) via `LD_PRELOAD`, sweeping the
number of retained INT8 slices 3..16, in two input regimes: narrow
(uniform [0,1)) and wide (random exponents 2^-15..2^15). Accuracy is the
relative Frobenius error against the cuBLAS FP64 reference.

Findings (accuracy from `results_ozimmu.csv`; throughput and energy from the
window-matched timed sweep in `results_ozimmu_energy.csv`, as in Table 6):

- Uniform-input error is at its plateau at **8 slices** (1.638e-15 at 8,
  1.631e-15 at 9). Wide-range error falls from 4.837e-15 at 8 slices to
  2.105e-15 at **9** and stays there through 16. Neither regime needed 12
  slices at K=4096.
- In the timed sweep, native cuBLAS DGEMM ran at 15.2 TFLOP/s; 8 and 9
  slices ran at 5.7 and 4.6 TFLOP/s. Only 3 and 4 slices beat native DGEMM,
  at 5.7e-6 and 5.9e-8 relative error. (In the accuracy run, which used no
  5 s timed loop, the uniform-input cuBLAS reference read 13.0 TFLOP/s; the
  emulated configurations agree with the timed sweep to within 3%.)

**Size sweep** (`sizes_a100_20261203/`, script `run_exp2c_sizes.sh` / the
archived `ozsizes.sbatch`): the same driver at 2048^3 and 8192^3, 6..12
slices. The plateau slice counts are unchanged (8 for uniform, 9 for wide
inputs); the plateau rises with K (1.2e-15 at 2048, 2.3e-15 at 8192, uniform).
At 8 slices emulation reaches 0.25x (2048) and 0.48x (8192) of native DGEMM.

Build & run: `./run_exp2c.sh` (builds `dgemm_bench`, sweeps modes via
`OZIMMU_COMPUTE_MODE=fp64_int8_<k>`, then `analyze_ozimmu.py` joins timing
and accuracy into `results_ozimmu.csv`).

## exp3_energy — energy per slice count (Section 7, energy-aware splitting)

`run_exp3.sh` (in `exp2c_ozimmu/`) repeats the slice scan with
window-matched 50 ms `nvidia-smi` power sampling: the benchmark touches
sentinel files immediately before and after the timed GEMM loop, the sampler
runs only between the two sentinels, and the loop is extended to at least
5 s so that each window holds >= 80 samples. Energy = in-window mean power
x per-GEMM time from the same window; see `results_ozimmu_energy.csv`.

Findings (window-matched re-measurement, 2026-10-22; supersedes the earlier
whole-process-sampled numbers, which under-read power on short runs):

- **Device power is pinned near the card's 250 W limit for every
  configuration** (245-251 W, including the cuBLAS reference), so energy
  per GEMM tracks per-GEMM time.
- **Time-optimal and energy-optimal coincide here**: 3 slices is both the
  fastest (4.8 ms, 28.6 TFLOP/s) and the cheapest (8.8 pJ/FLOP)
  configuration — cheaper per FLOP than native cuBLAS DGEMM (16.1 pJ/FLOP),
  because it is ~1.9x faster at essentially the same power. Energy per GEMM
  grows superlinearly with the slice count (1.2 J at 3 slices -> 21.1 J at
  16 slices).
- **With uniform inputs at nine slices, emulation costs about 3.4x the
  energy per FLOP of native DGEMM** (54.4 vs 16.1 pJ/FLOP). The time/energy
  split of the emulated path is dominated by the same slice count, so for
  this system there is no energy-optimal split distinct from the
  time-optimal one; the survey's hypothesis remains open specifically for
  bandwidth-bound P2 pipelines (dequantization), which this experiment does
  not cover.
