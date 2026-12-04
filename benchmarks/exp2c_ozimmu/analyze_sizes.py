#!/usr/bin/env python3
"""Relative Frobenius error per (size, regime, slices) for run_exp2c_sizes.sh."""
import csv
import numpy as np

rows, refs = [], {}
for line in open("results_ozimmu_sizes_raw.csv"):
    n, regime, k, _n, _reg, ms, tflops = line.strip().split(",")
    key = (n, regime)
    if key not in refs:
        ref = np.fromfile(f"C_{n}_{regime}_ref.bin", dtype=np.float64)
        refs[key] = (ref, np.linalg.norm(ref))
    ref, norm = refs[key]
    err = 0.0 if k == "ref" else np.linalg.norm(
        np.fromfile(f"C_{n}_{regime}_{k}.bin", dtype=np.float64) - ref) / norm
    rows.append({"n": n, "regime": regime, "slices": k, "ms": ms,
                 "tflops": tflops, "rel_fro_error": f"{err:.3e}"})

with open("results_ozimmu_sizes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
