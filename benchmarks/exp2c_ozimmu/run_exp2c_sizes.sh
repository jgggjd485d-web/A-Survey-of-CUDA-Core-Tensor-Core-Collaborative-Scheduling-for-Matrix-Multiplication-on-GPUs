#!/usr/bin/env bash
# Supplementary ozIMMU sweep over GEMM size (R2#2): checks whether the 8-vs-9
# slice plateau observed at 4096^3 moves with the inner dimension K.
# Accuracy and throughput only (energy runs remain at 4096^3, see run_exp3.sh).
#
# usage: OZ=/path/to/libozimmu.so bash run_exp2c_sizes.sh [sm_80|sm_89]
# Run inside a single-GPU allocation (e.g. wrap with srun on the cluster).
set -euo pipefail
cd "$(dirname "$0")"
: "${OZ:?set OZ to libozimmu.so}"
arch=${1:-sm_80}
REPS=20
nvcc -O3 -arch="$arch" dgemm_bench.cu -o dgemm_bench -lcublas
out=results_ozimmu_sizes_raw.csv
: > "$out"
for n in 2048 8192; do
  for regime in narrow wide; do
    OZIMMU_COMPUTE_MODE=dgemm LD_PRELOAD=$OZ ./dgemm_bench $n $regime $REPS C_${n}_${regime}_ref.bin \
      | sed "s/^/$n,$regime,ref,/" | tee -a "$out"
    for k in 6 7 8 9 10 11 12; do
      OZIMMU_COMPUTE_MODE=fp64_int8_$k LD_PRELOAD=$OZ ./dgemm_bench $n $regime $REPS C_${n}_${regime}_$k.bin \
        | sed "s/^/$n,$regime,$k,/" | tee -a "$out"
    done
  done
done
echo "Raw timings in $out; compute relative Frobenius errors against C_<n>_<regime>_ref.bin as in analyze_ozimmu.py."
