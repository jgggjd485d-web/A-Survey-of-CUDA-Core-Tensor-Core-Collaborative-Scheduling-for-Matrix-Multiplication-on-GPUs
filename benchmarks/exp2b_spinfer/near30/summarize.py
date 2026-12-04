"""Validate and summarize paired SpInfer and cuBLAS timings."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile


M = K = 8192
TOKEN_COUNTS = (8, 16, 32)
SPARSITIES = (25, 30, 35, 40, 50, 60, 70, 80, 90)
REPEATS = set(range(1, 6))
INTEGER_FIELDS = ("n", "sparsity", "repeat", "seed", "tile_capacity")
FLOAT_FIELDS = (
    "spinfer_ms", "cublas_ms", "rel_l2", "max_abs",
    "actual_sparsity_pct", "max_ref_abs",
)


def read_records(path):
    with path.open(encoding="utf-8", newline="") as raw_file:
        reader = csv.DictReader(raw_file)
        columns = set(INTEGER_FIELDS + FLOAT_FIELDS)
        if (not reader.fieldnames or len(reader.fieldnames) != len(columns)
                or set(reader.fieldnames) != columns):
            raise ValueError("unexpected raw.csv header")
        for line, record in enumerate(reader, 2):
            try:
                if None in record:
                    raise ValueError("extra fields")
                row = {key: int(record[key]) for key in INTEGER_FIELDS}
                row.update({key: float(record[key]) for key in FLOAT_FIELDS})
                check_record(row)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            yield row


def check_record(row):
    if any(not math.isfinite(row[key]) for key in FLOAT_FIELDS):
        raise ValueError("nonfinite timing, error, reference scale or sparsity")
    if min(row["spinfer_ms"], row["cublas_ms"], row["max_ref_abs"]) <= 0:
        raise ValueError("nonpositive timing or reference scale")
    if (row["seed"] != 1 or not 0 < row["tile_capacity"] <= 4096
            or row["tile_capacity"] % 64):
        raise ValueError("unexpected input seed or tile capacity")
    if abs(row["actual_sparsity_pct"] - row["sparsity"]) > 0.1:
        raise ValueError("realized sparsity more than 0.1 percentage point off target")
    if not 0 <= row["rel_l2"] <= 0.001:
        raise ValueError("relative L2 error exceeds 0.001 or is negative")
    if not 0 <= row["max_abs"] <= 0.005 * row["max_ref_abs"]:
        raise ValueError("maximum error exceeds 0.005 × peak reference or is negative")


def dense_tflops(n, milliseconds, m=M):
    return (2 * m * n * K) / (milliseconds * 1e9)


def aggregate(n, sparsity, rows, m=M):
    spinfer = [row["spinfer_ms"] for row in rows]
    cublas = [row["cublas_ms"] for row in rows]
    speedups = [dense / sparse for dense, sparse in zip(cublas, spinfer)]
    return {
        "n": n,
        "sparsity": sparsity,
        "repeats": len(rows),
        "spinfer_ms": median(spinfer),
        "cublas_ms": median(cublas),
        "spinfer_tflops": dense_tflops(n, median(spinfer), m),
        "cublas_tflops": dense_tflops(n, median(cublas), m),
        "speedup": median(speedups),
        "min_speedup": min(speedups),
        "max_speedup": max(speedups),
        "max_rel_l2": max(row["rel_l2"] for row in rows),
        "max_abs_err": max(row["max_abs"] for row in rows),
        "actual_sparsity_pct": rows[0]["actual_sparsity_pct"],
        "tile_capacity": rows[0]["tile_capacity"],
    }


def summarize_grid(records, sparsities, repeat_ids, token_counts=TOKEN_COUNTS, m=M):
    grid = {(n, s): {} for n in token_counts for s in sparsities}
    for row in records:
        key = (row["n"], row["sparsity"])
        repeat = row["repeat"]
        if key not in grid or repeat not in repeat_ids:
            raise ValueError(f"unexpected condition {key} or repeat {repeat}")
        if repeat in grid[key]:
            raise ValueError(f"duplicate condition {key}, repeat {repeat}")
        grid[key][repeat] = row

    summary = []
    for (n, s), group in sorted(grid.items()):
        missing = sorted(repeat_ids.difference(group))
        if missing:
            raise ValueError(f"missing repeats {missing} for N={n}, sparsity={s}")
        for key in ("actual_sparsity_pct", "tile_capacity"):
            if len({row[key] for row in group.values()}) != 1:
                raise ValueError(f"{key} changed within N={n}, sparsity={s}")
        summary.append(aggregate(n, s, list(group.values()), m))
    for s in sparsities:
        inputs = {(row["actual_sparsity_pct"], row["tile_capacity"])
                  for row in summary if row["sparsity"] == s}
        if len(inputs) != 1:
            raise ValueError(f"weight statistics differ across N at sparsity={s}")
    return summary


def write_summary(path, summary):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as output:
        writer = csv.DictWriter(output, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        for row in summary:
            writer.writerow(
                {key: format(value, ".10g") if isinstance(value, float) else value
                 for key, value in row.items()}
            )
    Path(output.name).replace(path)


def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", nargs="?", type=Path, default=folder / "raw.csv")
    parser.add_argument("output", nargs="?", type=Path, default=folder / "summary.csv")
    args = parser.parse_args()
    try:
        summary = summarize_grid(read_records(args.raw), SPARSITIES, REPEATS)
        write_summary(args.output, summary)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Verified {sum(row['repeats'] for row in summary)} pairs in "
          f"{len(summary)} conditions; wrote {args.output}")


if __name__ == "__main__":
    main()
