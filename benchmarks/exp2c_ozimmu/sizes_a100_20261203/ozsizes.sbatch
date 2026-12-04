#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:30:00
#SBATCH --job-name=ozsizes
#SBATCH --output=slurm-%j.log
# R2#2 supplementary: ozIMMU accuracy/throughput vs GEMM size on the A100.
# Same dgemm_bench driver and library as the 4096^3 study; only n changes.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${OZ:?Set OZ to the ozIMMU shared library}"
PY=${PY:-python3}
REPS=20
date -u; hostname
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv
nvcc --version | tail -2
nvcc -O3 -arch=sm_80 dgemm_bench.cu -o dgemm_bench -lcublas

out=results_ozimmu_sizes.csv
echo "n,regime,slices,ms,tflops,rel_fro_error" > $out
for n in 2048 8192; do
  for regime in narrow wide; do
    line=$(OZIMMU_COMPUTE_MODE=dgemm LD_PRELOAD=$OZ ./dgemm_bench $n $regime $REPS ref.bin)
    IFS=, read -r _ _ ms tf <<< "$line"
    echo "$n,$regime,ref,$ms,$tf,0" | tee -a $out
    for k in 6 7 8 9 10 11 12; do
      line=$(OZIMMU_COMPUTE_MODE=fp64_int8_$k LD_PRELOAD=$OZ ./dgemm_bench $n $regime $REPS c.bin)
      IFS=, read -r _ _ ms tf <<< "$line"
      err=$($PY -c "import numpy as np; r=np.fromfile('ref.bin');c=np.fromfile('c.bin');print('%.3e'%(np.linalg.norm(c-r)/np.linalg.norm(r)))")
      echo "$n,$regime,$k,$ms,$tf,$err" | tee -a $out
      rm -f c.bin
    done
    rm -f ref.bin
  done
done
date -u
echo DONE
