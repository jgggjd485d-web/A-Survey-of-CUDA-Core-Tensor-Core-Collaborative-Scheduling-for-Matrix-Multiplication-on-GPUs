# SpInfer on the A100 and RTX 4090

Both devices completed all 295 paired timings per GPU. The two runs used an A100-PCIe-40GB at a 250 W power limit (nvcc 12.1.66, cuBLAS 12.1.0) and a GeForce RTX 4090 at a 450 W limit (nvcc 12.1.105, cuBLAS 12.1.3). The matched comparisons characterize these device and software configurations. The largest relative Frobenius error over all 590 pairs was 0.0003284.

This experiment measures dense FP16 cuBLAS and SpInfer on both GPUs for two weight matrices, `8192 × 8192` and `28672 × 8192` (M × K). The primary grid holds split-K at 7. Each GPU and shape combination covers token counts 8, 16 and 32 and nominal weight sparsities of 25%, 30%, 35%, 40%, 50%, 60%, 70%, 80% and 90%. The smaller A100 matrix is remeasured in the same allocation as the larger matrix. The [earlier single-device batch](../near30/README.md) remains available separately.

## Results at 30% sparsity

Median paired speedup is the cuBLAS time divided by the SpInfer time. All twelve primary measurements below use split-K 7.

| Device | Weight shape (M × K) | N = 8 | N = 16 | N = 32 |
| --- | --- | ---: | ---: | ---: |
| A100 | 8192 × 8192 | 0.972 | 0.941 | 0.813 |
| A100 | 28672 × 8192 | 0.989 | 0.957 | 0.913 |
| RTX 4090 | 8192 × 8192 | 1.309 | 1.290 | 1.472 |
| RTX 4090 | 28672 × 8192 | 1.326 | 1.307 | 1.387 |

For M=28672 and N=16, split-K 4 gave 0.955 on A100 and 1.325 on RTX 4090. Across both split factors, all ten timing pairs at this shape and 30% sparsity favored cuBLAS on A100 and SpInfer on RTX 4090. The six RTX 4090 series all showed a SpInfer lead at 25%, the lowest measured level. On the A100, the first sampled median lead lay in the intervals 35–40%, 40–50% and 80–90% for the square shape, and 30–35%, 35–40% and 50–60% for the taller shape, in order of increasing N. For the square case at N=32 the 80% medians lay on opposite sides of parity in the two separate A100 runs (1.0022 previously, 0.99995 in the matched run).

## Measurement protocol

The two devices use the same SpInfer source, CPU input generator and CUDA benchmark driver. The builds target `sm_80` for the A100 and `sm_89` for the RTX 4090. The driver sizes dynamic shared memory from the actual maximum number of packed weights per tile and pads the terminal prefetch offsets. Its bitmap packer, GPU compute kernel and split-K reduction come from the released SpInfer code. The dense baseline uses cuBLAS algorithm 0, FP16 inputs and output, and FP32 accumulation. Weights are packed in advance. Both implementations operate on the same resident device inputs.

Each configuration uses the released random input distribution and seed 1. For each GPU the two shapes and the split-K check run serially on the same allocated card. Each implementation receives 20 warmup calls. Five pairs of CUDA-event measurements follow, each timing 1,000 calls per implementation. Launch order alternates between pairs. Repeated GEMMs reuse the same resident buffers without flushing the GPU cache. Timings measure variability on fixed input matrices. The driver checks every output element for finiteness and compares it with cuBLAS after each pair. The relative Frobenius error limit is 0.001. The maximum absolute difference limit is 0.005 times the maximum absolute reference element.

The focused split-K check uses M=28672, K=8192 and N=16 at 25%, 30%, 35%, 40% and 50% sparsity. The released benchmark script assigns split-K 4 to this weight shape and 7 to the square shape. That script sweeps 40%, 50%, 60% and 70%. We include split-K 4 at 30% as a configuration check alongside the public paper's reported point. [SpInfer paper, Fig. 1](https://www.cse.ust.hk/~weiwa/papers/eurosys25-fall-spinfer.pdf#page=2) · [Released configuration script](https://github.com/HPMLL/SpInfer_EuroSys25/blob/main/kernel_benchmark/run_all_main.sh)

## Reproduction and data files

In a suitable single-GPU allocation, select the platform's CUDA toolkit and compiler, then use the [shared runner](../near30/run_a100.sh). Each invocation expects a fresh output directory. For example, run the following from this directory with an upstream source checkout at `$SPINFER_ROOT`, using `a100` or `rtx4090` for `$GPU`.

```sh
bash ../near30/run_a100.sh "$SPINFER_ROOT" "${GPU}_m28672" "$GPU" 28672
bash ../near30/run_a100.sh "$SPINFER_ROOT" "${GPU}_m8192" "$GPU" 8192
bash ../near30/run_a100.sh "$SPINFER_ROOT" "${GPU}_m28672_split4" "$GPU" 28672 4
```

The files under `results/` retain per-batch raw paired times, source checksums, toolkit and linked-library records, and compressed per-case output. `python3 compare.py` validates the grid, the raw rows against those logs, the realized sparsities, full-output errors, device identity and source hashes. It also compares the fingerprints of both FP16 matrices across GPUs and split-K settings for each matched input.

- [Primary measurements](summary.csv) include medians, dense-equivalent TFLOP/s, minimum and maximum paired speedups, and errors for all 108 main configurations. Throughput uses `2 × M × K × N`.
- [Split-K sensitivity](splitk4.csv) contains the ten additional configurations.
- [30% comparisons](comparisons_30.csv) show the two median latencies in microseconds, the median paired speedup and the number of repeats in which SpInfer leads. A speedup above one favors SpInfer. The interval marks the first observed change from a paired median at or below one to one above it, without interpolation. Individual repeated ratios can fall on either side of one near parity.

