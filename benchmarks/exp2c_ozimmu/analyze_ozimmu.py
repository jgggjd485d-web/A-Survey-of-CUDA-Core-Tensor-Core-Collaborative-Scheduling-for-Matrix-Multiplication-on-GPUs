#!/usr/bin/env python3
"""Compute relative Frobenius error of each ozIMMU slice count vs the cuBLAS
DGEMM reference, and join with the timing CSV -> results_ozimmu.csv."""
import csv
import numpy as np

N = 4096
rows = []
for regime in ("narrow", "wide"):
    ref = np.fromfile(f"C_{regime}_ref.bin", dtype=np.float64)
    ref_norm = np.linalg.norm(ref)
    with open("results_ozimmu_raw.csv") as f:
        for line in f:
            r, k, n, reg, ms, tflops = line.strip().split(",")
            if r != regime:
                continue
            if k == "ref":
                err = 0.0
            else:
                c = np.fromfile(f"C_{regime}_{k}.bin", dtype=np.float64)
                err = np.linalg.norm(c - ref) / ref_norm
            rows.append({"regime": regime, "slices": k, "ms": ms,
                         "tflops": tflops, "rel_fro_error": f"{err:.3e}"})

with open("results_ozimmu.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
print("wrote results_ozimmu.csv")
