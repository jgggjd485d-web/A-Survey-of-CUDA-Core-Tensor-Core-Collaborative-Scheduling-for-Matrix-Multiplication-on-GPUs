# A100 measurements around 30% weight sparsity

The comparison uses FP16 SpInfer and dense FP16 cuBLAS for the same matrix product on an A100-PCIE-40GB. The weights have shape `M = K = 8192`. The output has `N = 8, 16, 32` columns. SpInfer uses `SplitK = 7`. The sweep requests 25%, 30%, 35%, 40%, 50%, 60%, 70%, 80% and 90% sparsity. Repeating the six higher levels alongside the new ones keeps all timings in this sweep comparable.

## Results

The December 2, 2026 run used an A100-PCIE-40GB with a 250 W power limit, CUDA 12.1.66 and driver 535.104.12. At the requested 30% point the packed matrix contained 29.99524% zeros. Dense cuBLAS was faster in all 15 paired timings at this point. The timing columns below give median microseconds per multiplication. Speedup is the median paired cuBLAS/SpInfer latency ratio.

| N | SpInfer (µs) | cuBLAS (µs) | SpInfer speedup | Adjacent sparsities bracketing median parity |
| ---: | ---: | ---: | ---: | --- |
| 8 | 112.98 | 109.31 | 0.968× | 35%–40% |
| 16 | 117.50 | 110.22 | 0.934× | 40%–50% |
| 32 | 134.61 | 110.40 | 0.816× | 70%–80% |

The intervals identify adjacent sampled points where the median paired ratio crosses one. For example, at `N = 32` and 80% sparsity the median ratio was 1.002 and individual ratios ranged from 0.999 to 1.031. At `N = 8` the five repeats also span parity at both 35% and 40%. Across the 135 pairs the largest relative Frobenius error was 0.000329 (rounded up), and the largest absolute output difference was 0.0625. Realized sparsity stayed within 0.011 percentage point of its target.

The [raw paired measurements](raw.csv), [summary](summary.csv) and [GPU run log](evidence/run.log) record the results and environment.

## Measurement

The driver seeds the input generator with 1. At each targeted sparsity, all three token counts use the same weights. The driver counts set bits in the packed bitmap to report realized sparsity, then performs all timing on prepacked, device-resident inputs. Each implementation gets 20 warmup calls. Each of five paired repeats times 1,000 calls per implementation with CUDA events and divides the elapsed time by 1,000. The driver alternates which implementation runs first. The cuBLAS baseline uses FP16 inputs and output, FP32 accumulation, default math mode and algorithm 0.

The driver checks every output against cuBLAS after every timing pair. Both outputs must be finite, the reference norm must be positive, the relative Frobenius error must be at most 0.001, and the largest absolute difference must be at most 0.005 times the largest absolute reference element. A failed case terminates the run. The repeated timings characterize execution variation for a fixed input seed.

## Reproduction

Provide a CUDA toolkit with `nvcc`, a GPU allocation on one A100-PCIE-40GB, and the SpInfer source tree used for the archived sweep. From this directory, run the following with a new output directory.

```sh
bash run_a100.sh /path/to/SpInfer /path/to/new-output
python3 summarize.py /path/to/new-output/raw.csv /path/to/new-output/summary.csv
```

The runner builds an isolated copy. For each 64 × 64 weight tile, the upstream packer pads the number of stored FP16 values to a multiple of eight. The launcher reserves space for the largest such tile, rounded up to a multiple of 64 FP16 values, in place of the original fixed allowance of 2,304 FP16 values. The benchmark pads the terminal metadata offsets used when draining the kernel prefetch loop. It retains the upstream bitmap packer, SpInfer compute kernel, split-K reduction and dense comparison.

The run records the GPU, toolkit, linked libraries, upstream source hashes and per-configuration logs. Running `python3 summarize.py` alongside the published `raw.csv` regenerates `summary.csv` and verifies all 135 records against the expected grid and numerical tolerances.

## Reading the summary

Each row of `summary.csv` represents one token count and one nominal sparsity. Latencies are medians over repeated timings. Dense-equivalent throughput uses `2 × M × N × K` operations for both implementations. The `speedup` column is the median of the **paired** ratios `cuBLAS time / SpInfer time`. A value below one means dense cuBLAS was faster. The minimum and maximum paired ratios show the observed spread across repeats.
