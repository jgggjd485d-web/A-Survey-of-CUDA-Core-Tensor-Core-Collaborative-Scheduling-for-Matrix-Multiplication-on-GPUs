#!/usr/bin/env bash
# Run on the GPU selected by the scheduler. The original two-argument
# invocation reproduces the square A100 sweep.
set -euo pipefail

if [[ $# != 2 && $# != 4 && $# != 5 ]]; then
    echo "usage: bash run_a100.sh SPINFER_ROOT NEW_OUTPUT_DIRECTORY [a100|rtx4090 M [split_k]]" >&2
    exit 2
fi
gpu=${3:-a100}
m=${4:-8192}
split=${5:-7}
case "$gpu" in
    a100) export SPINFER_EXPECTED_MODEL=A100-PCIE-40GB SPINFER_EXPECTED_CC=80 ;;
    rtx4090) export SPINFER_EXPECTED_MODEL='GeForce RTX 4090' SPINFER_EXPECTED_CC=89 ;;
    *) echo "Unknown GPU: $gpu" >&2; exit 2 ;;
esac
export SPINFER_CUDA_ARCH="sm_${SPINFER_EXPECTED_CC}"
case "$m:$split" in
    8192:7|28672:7) levels=(40 25 70 30 90 35 50 80 60); token_counts=(8 16 32) ;;
    28672:4) levels=(40 25 30 35 50); token_counts=(16) ;;
    *) echo "Unsupported shape or split factor: $m, $split" >&2; exit 2 ;;
esac
# Optional overrides for supplementary sweeps, e.g. LEVELS="10 15 20" TOKENS="8 16 32".
if [[ -n "${LEVELS:-}" ]]; then read -r -a levels <<< "$LEVELS"; fi
if [[ -n "${TOKENS:-}" ]]; then read -r -a token_counts <<< "$TOKENS"; fi
source_root=$(cd "$1" && pwd)
runner_dir=$(cd "$(dirname "$0")" && pwd)
mkdir "$2"
output_dir=$(cd "$2" && pwd)
mkdir "$output_dir/logs"
exec > >(tee -a "$output_dir/run.log") 2>&1
date -u
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "study_gpu=$gpu m=$m k=8192 split_k=$split arch=$SPINFER_CUDA_ARCH"
nvidia-smi --query-gpu=name,uuid,pci.bus_id,memory.total,driver_version,power.limit --format=csv
nvcc --version
sha256sum "$source_root/csrc/"* "$source_root/kernel_benchmark/spmm_test.cu" "$source_root/kernel_benchmark/spmm_test_utils.h" > "$output_dir/upstream-sources.sha256"
python3 "$runner_dir/prepare_driver.py" "$source_root" "$output_dir/buildtree"
bash "$output_dir/buildtree/build_near30.sh" > "$output_dir/build.log" 2>&1
benchmark="$output_dir/buildtree/near30"
ldd "$benchmark" > "$output_dir/libraries.txt"
echo "Running 40% control before the sweep"
"$benchmark" "$m" 8192 16 40 "$split" 5 1 > "$output_dir/logs/preflight.log" 2>&1
echo 'n,sparsity,repeat,spinfer_ms,cublas_ms,rel_l2,max_abs,actual_sparsity_pct,seed,tile_capacity,max_ref_abs' > "$output_dir/raw.partial.csv"
for level in "${levels[@]}"; do
    for tokens in "${token_counts[@]}"; do
        log="$output_dir/logs/n${tokens}_s${level}.log"
        echo "Measuring N=$tokens, requested sparsity=$level%"
        "$benchmark" "$m" 8192 "$tokens" "$level" "$split" 5 1 > "$log" 2>&1
        awk -F, -v n="$tokens" -v s="$level" '
            /^RESULT,/ {
                if (NF != 12 || $2 != n || $3 != s) bad=1
                count++
                sub(/^RESULT,/, "")
                print
            }
            END { if (count != 5 || bad) exit 1 }
        ' "$log" >> "$output_dir/raw.partial.csv"
    done
done
mv "$output_dir/raw.partial.csv" "$output_dir/raw.csv"
date -u

