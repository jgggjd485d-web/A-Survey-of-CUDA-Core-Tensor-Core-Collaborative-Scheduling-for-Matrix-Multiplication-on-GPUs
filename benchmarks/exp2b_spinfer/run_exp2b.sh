#!/bin/bash
# Experiment 2b: SpInfer sparsity crossover (survey Figure 5, lane 2).
# Claim under test: SpInfer beats dense cuBLAS from ~30% sparsity (reported
# on RTX 4090 / A6000). We re-measure the crossover on A100-PCIE-40GB with
# the authors' own artifact (HPMLL/SpInfer_EuroSys25, spmm_test), sweeping
# sparsity 0..90% at N = 8/16/32 tokens, M = K = 8192, SplitK = 7.
#
# Prereq: build SpInfer per its README:
#   cd spinfer/build && make SMS=80 CUDA_PATH=$CUDA_HOME -j8
#   cd ../kernel_benchmark && make SMS=80 CUDA_PATH=$CUDA_HOME SPMM_PATH=<spinfer root>
# (only spmm_test is needed; the sputnik/SparTA baseline targets can be
# skipped -- they are x86-centric and not required for the cuBLAS comparison)
: "${SPINFER_ROOT:?Set SPINFER_ROOT to a built SpInfer checkout}"
export LD_LIBRARY_PATH="$SPINFER_ROOT/build:${LD_LIBRARY_PATH:-}"
cd "$SPINFER_ROOT/kernel_benchmark" || exit 1

OUT=results_spinfer_sparsity.csv
echo "N,sparsity,kernel,ms,tflops" > $OUT
for n in 8 16 32; do
  for s in 0 10 20 30 40 50 60 70 80 90; do
    ./spmm_test 8192 8192 $n $s 7 2>/dev/null | grep -E "FlashLLM_v1|SpInfer|CuBlas_TC" | \
    while read line; do
      kern=$(echo "$line" | awk '{print $1}')
      ms=$(echo "$line" | grep -oE "Time/ms: [0-9.]+" | awk '{print $2}')
      tf=$(echo "$line" | grep -oE "TFLOPs: [0-9.]+" | awk '{print $2}')
      echo "$n,$s,$kern,$ms,$tf" >> $OUT
    done
  done
done
