#!/bin/bash
# Experiment 3 (window-matched version, 2026-10-20): energy per slice count
# for ozIMMU (survey Section 7.2, "energy-aware split selection").
#
# Difference from the original run_exp3.sh: the power sampler now brackets
# exactly the timed GEMM loop. dgemm_bench touches pwr_ready right before
# the timed phase and pwr_done right after it (and extends the phase to at
# least MIN_SECONDS, default 5 s); the sampler runs only between the two
# sentinels. Energy = mean sampled power x measured per-GEMM time, where
# both factors now come from the same window. The original script sampled
# over the whole process (CPU data generation, copies, warmup, result
# write-back) but multiplied by the GEMM-loop-only time.
#
# Build:  nvcc -O2 -o dgemm_bench dgemm_bench.cu -lcublas
# Run inside an allocated A100 job:  bash run_exp3.sh
set -u
cd "$(dirname "$0")"
OZ=~/cc-tc-benchmarks/ozIMMU/build/libozimmu.so
PY=~/miniconda3/envs/ctc/bin/python
OUT=results_ozimmu_energy.csv
echo "slices,ms,tflops,avg_W,mJ_per_gemm,pJ_per_flop" > "$OUT"

run_one() {
  local mode=$1 tag=$2
  rm -f pwr_ready pwr_done pwr_tmp.txt
  PWR_READY_FILE=pwr_ready PWR_DONE_FILE=pwr_done \
    OZIMMU_COMPUTE_MODE=$mode LD_PRELOAD=$OZ ./dgemm_bench 4096 narrow 30 /dev/null > run_line.txt &
  local bench=$!
  while [ ! -f pwr_ready ]; do sleep 0.02; done
  nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits -lms 50 > pwr_tmp.txt &
  local sampler=$!
  while [ ! -f pwr_done ]; do sleep 0.02; done
  kill $sampler 2>/dev/null; wait $sampler 2>/dev/null
  wait $bench
  local line ms tf w
  line=$(cat run_line.txt)
  ms=$(echo "$line" | cut -d, -f3)
  tf=$(echo "$line" | cut -d, -f4)
  w=$(awk '{s+=$1; n++} END {printf "%.1f", s/n}' pwr_tmp.txt)
  TAG=$tag MS=$ms TF=$tf W=$w $PY - <<'EOF'
import os
tag, ms, tf, w = os.environ["TAG"], float(os.environ["MS"]), float(os.environ["TF"]), float(os.environ["W"])
fl = 2.0 * 4096**3
print(f"{tag},{ms},{tf},{w},{w*ms:.1f},{w*ms*1e-3/fl*1e12:.1f}")
EOF
}

run_one dgemm ref >> "$OUT"
for k in 3 4 5 6 7 8 9 10 12 14 16; do
  run_one fp64_int8_$k $k >> "$OUT"
done
cat "$OUT"
