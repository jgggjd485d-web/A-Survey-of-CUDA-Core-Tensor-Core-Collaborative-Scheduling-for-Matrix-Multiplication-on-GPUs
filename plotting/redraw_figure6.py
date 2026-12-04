"""Generate Figure 6 and its data table from the benchmark timings."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

PRIMARY = "#1B4F72"
PARTIAL = "#A9C6DE"
RED = "#C0392B"
GRAY = "#7F8C8D"

figure_dir = Path(__file__).resolve().parent
benchmarks = figure_dir.parent / "benchmarks"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


import matplotlib.font_manager as fm
font_dir = Path("/System/Library/Fonts/Supplemental")
for filename in ("Times New Roman.ttf", "Times New Roman Bold.ttf", "Times New Roman Italic.ttf"):
    font_path = font_dir / filename
    if font_path.is_file():
        fm.fontManager.addfont(str(font_path))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 13,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
})

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
fig.subplots_adjust(left=0.085, right=0.925, top=0.97, bottom=0.30, wspace=0.48)

CAPTION_Y = -0.34  # axes-fraction position of the sub-captions below the axes

# ---------------- (a) exp1: no additive peak ----------------
ax = axes[0]
cats = ["FP16\nTC", "FP16\nTC+CC", "FP64\nTC", "FP64\nTC+CC"]
mix = {
    (row["mode"], int(row["fma_warps"])): row
    for row in read_rows(benchmarks / "exp1_issue_mix" / "results_issue_mix.csv")
    if row["sweep"] == "add" and row["mma_warps"] == "8"
}
runs = [mix[mode, fma] for mode in ("fp16", "fp64") for fma in (0, 8)]
tc = [float(row["mma_tflops"]) for row in runs]
cc = [float(row["fma_tflops"]) for row in runs]
totals = [float(row["total_tflops"]) for row in runs]
x = np.arange(4)
ax.bar(x, tc, 0.62, color=PRIMARY, label="TC")
ax.bar(x, cc, 0.62, bottom=tc, color=RED, label="CC (added)")
for i, total in enumerate(totals):
    ax.text(i, total + 4, f"{total:.1f}", ha="center", fontsize=10.5)
ax.axhline(totals[0], color=GRAY, lw=0.7, ls=":")
ax.set_xticks(x)
ax.set_xticklabels(cats, fontsize=9)
ax.set_ylabel("TFLOP/s")
ax.set_ylim(0, 215)
ax.text(0.5, CAPTION_Y, "(a) MMA and FMA throughput (A100)",
        transform=ax.transAxes, ha="center", va="top", fontsize=10.5)
ax.legend(fontsize=9, frameon=True, facecolor="white", framealpha=1.0, edgecolor="none", loc="upper right", handlelength=1.0)
ax.text(2.5, 60, f"FP64 gain\n{totals[3] / totals[2] - 1:+.0%}", ha="center", fontsize=10.5, color=RED)

# ---------------- (b) exp2b: paired SpInfer / cuBLAS speedup ----------------
ax = axes[1]
measurements = read_rows(benchmarks / "exp2b_spinfer" / "cross_platform" / "summary.csv")

sparsities = (25, 30, 35, 40, 50, 60, 70, 80, 90)
tokens = (8, 16, 32)
speeds = {}
for row in measurements:
    key = row["gpu"], int(row["m"]), int(row["n"]), int(row["sparsity"])
    if key in speeds or int(row["k"]) != 8192:
        raise ValueError(f"Duplicate configuration or unexpected inner dimension: {key}")
    value = float(row["speedup"])
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid speedup for {key}")
    speeds[key] = value

platforms = [("a100", "A100", PRIMARY, "o"), ("rtx4090", "RTX 4090", RED, "s")]
shapes = [(8192, "8K", "-"), (28672, "28K", "--")]
required = {(gpu, m, n, s) for gpu, _, _, _ in platforms for m, _, _ in shapes
            for n in tokens for s in sparsities}
if speeds.keys() != required:
    raise ValueError("Expected one summary row for each of the 108 speedup measurements")

def first_win_bracket(values):
    for index, value in enumerate(values):
        if value > 1:
            if index == 0:
                return "at 25"
            return f"{sparsities[index - 1]}--{sparsities[index]}"
    return "---"

ax.axhline(1, color="0.40", lw=0.8, ls="--", zorder=0)
ax.axvline(30, color=GRAY, lw=0.8, ls=":", zorder=0)
table_rows = []
for gpu, name, color, marker in platforms:
    for m, shorthand, style in shapes:
        at_sixteen = [speeds[gpu, m, 16, s] for s in sparsities]
        ax.plot(sparsities, at_sixteen, color=color, marker=marker, ls=style,
                mfc=color if m == 8192 else "white", ms=3.2, lw=1.1,
                label=name if m == 8192 else "_nolegend_")
        at_thirty = [f"{speeds[gpu, m, n, 30]:.3f}" for n in tokens]
        brackets = [first_win_bracket([speeds[gpu, m, n, s] for s in sparsities]) for n in tokens]
        table_rows.append(" & ".join([name, str(m)] + at_thirty + brackets) + r" \\")

(figure_dir / "figure6-sparsity.tex").write_text(
    "% Generated from the cross-platform timing summary.\n"
    + r"\newcommand{\crossplatformrows}{%" + "\n" + "\n".join(table_rows) + "}\n",
    encoding="utf-8")
ax.set_xlabel("matrix sparsity (%)")
ax.set_ylabel("SpInfer speedup")
ax.set_xticks([30, 50, 70, 90])
ax.set_xlim(20, 95)
ax.margins(y=0.10)
ax.legend(fontsize=8.0, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
          loc="upper left", borderpad=0.16, handlelength=1.4, labelspacing=0.18)
ax.text(0.5, CAPTION_Y, "(b) SpInfer vs. cuBLAS ($N=16$)",
        transform=ax.transAxes, ha="center", va="top", fontsize=10.5)

# ---------------- (c) exp2c: slice crossover ----------------
ax = axes[2]
emulation = benchmarks / "exp2c_ozimmu"
energy = {row["slices"]: row for row in read_rows(emulation / "results_ozimmu_energy.csv")}
accuracy = {
    row["slices"]: float(row["rel_fro_error"])
    for row in read_rows(emulation / "results_ozimmu.csv")
    if row["regime"] == "narrow"
}
k = sorted(int(slices) for slices in energy if slices != "ref")
tf = [float(energy[str(slices)]["tflops"]) for slices in k]
err = [accuracy[str(slices)] for slices in k]
reference_rate = float(energy["ref"]["tflops"])
ax.semilogy(k, err, "-o", color=RED, ms=3.5, lw=1.2, label="rel. Frobenius error")
ax.axhline(np.finfo(np.float64).eps, color=GRAY, lw=0.7, ls=":")
ax.text(3.2, 1.1e-16, "FP64 machine epsilon", fontsize=9, color=GRAY, va="top")
ax.set_xlabel("retained INT8 slices")
ax.set_ylabel("rel. error", color=RED)
ax.tick_params(axis="y", labelcolor=RED)
ax.set_ylim(1e-17, 1e-4)
ax.set_xticks([3, 5, 7, 9, 11, 13, 16])
ax2 = ax.twinx()
ax2.plot(k, tf, "-s", color=PRIMARY, ms=3.5, lw=1.2, label="TFLOP/s")
ax2.axhline(reference_rate, color=PRIMARY, lw=0.7, ls=":")
ax2.text(15.8, reference_rate + 1.7, f"native DGEMM {reference_rate:.1f}", ha="right", fontsize=10, color=PRIMARY)
ax2.set_ylabel("TFLOP/s", color=PRIMARY)
ax2.tick_params(axis="y", labelcolor=PRIMARY)
ax2.set_ylim(0, 32)
ax.annotate("observed plateau\nfrom 8 slices", xy=(12, accuracy["12"]), xytext=(15.9, 2e-13),
            ha="right", fontsize=10,
            arrowprops=dict(arrowstyle="->", lw=0.6))
ax.text(0.5, CAPTION_Y, "(c) ozIMMU slice crossover (A100)",
        transform=ax.transAxes, ha="center", va="top", fontsize=10.5)

fig.savefig(figure_dir / "figure6.pdf")
print(f"Wrote figure6.pdf and figure6-sparsity.tex in {figure_dir}")
