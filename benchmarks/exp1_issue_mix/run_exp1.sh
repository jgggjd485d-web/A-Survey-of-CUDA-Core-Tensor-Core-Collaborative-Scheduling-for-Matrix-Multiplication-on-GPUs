#!/bin/bash
# Build and run Experiment 1 on one A100 (SLURM gpu partition).
# Two sweeps:
#   replace: 8 warps/block, MMA warps 8..0 (issue-slot contention)
#   add:     8 MMA warps + 0..8 extra FMA warps (additive-term test)
set -euo pipefail
cd "$(dirname "$0")"

module load compilers/cuda/11.6
nvcc -O3 -arch=sm_80 issue_mix.cu -o issue_mix

OUT=results_issue_mix.csv
echo "sweep,mode,mma_warps,fma_warps,mma_tflops,fma_tflops,total_tflops" > "$OUT"

srun -p gpu -N 1 --gres=gpu:1 -t 15 bash -c '
  module load compilers/cuda/11.6
  for m in fp16 fp64; do
    for w in 8 6 4 2 0; do
      ./issue_mix $m $w $((8 - w)) | sed "s/^/replace,/"
    done
    for x in 0 2 4 8; do
      ./issue_mix $m 8 $x | sed "s/^/add,/"
    done
    ./issue_mix $m 0 8 | sed "s/^/add,/"   # pure-CC reference at 8 warps
  done
' >> "$OUT"

echo "done -> $OUT"
cat "$OUT"
