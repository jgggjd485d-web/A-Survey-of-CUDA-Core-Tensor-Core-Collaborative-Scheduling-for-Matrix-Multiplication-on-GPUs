#!/bin/bash
# Measure accuracy against cuBLAS DGEMM and time each slice count on one A100.
# Figure 6(c) uses uniform inputs. Both input distributions are saved in the CSV.
set -euo pipefail
cd "$(dirname "$0")"

module load compilers/cuda/12.1
OZ=~/cc-tc-benchmarks/ozIMMU/build/libozimmu.so
N=4096
REPS=20

nvcc -O3 -arch=sm_80 dgemm_bench.cu -o dgemm_bench -lcublas

srun -p gpu -N 1 --gres=gpu:1 -t 30 bash -lc "
  cd $PWD
  module load compilers/cuda/12.1
  for regime in narrow wide; do
    # reference: passthrough cuBLAS DGEMM
    OZIMMU_COMPUTE_MODE=dgemm LD_PRELOAD=$OZ ./dgemm_bench $N \$regime $REPS C_\${regime}_ref.bin | sed \"s/^/\$regime,ref,/\"
    for k in 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do
      OZIMMU_COMPUTE_MODE=fp64_int8_\$k LD_PRELOAD=$OZ ./dgemm_bench $N \$regime $REPS C_\${regime}_\$k.bin | sed \"s/^/\$regime,\$k,/\"
    done
  done
" | tee results_ozimmu_raw.csv

~/miniconda3/envs/ctc/bin/python analyze_ozimmu.py
