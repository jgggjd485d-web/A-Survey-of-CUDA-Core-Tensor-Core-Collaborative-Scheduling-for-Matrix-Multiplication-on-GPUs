"""Verify the two-device sweep, aggregate paired timings, and identify parity brackets."""

import argparse
import csv
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "near30"))
from summarize import REPEATS, SPARSITIES, TOKEN_COUNTS, read_records, summarize_grid, write_summary


GPUS = {"a100": ("NVIDIA A100-PCIE-40GB", "8.0"), "rtx4090": ("NVIDIA GeForce RTX 4090", "8.9")}
SHAPES = ((8192, 7), (28672, 7), (28672, 4))
SENSITIVITY_LEVELS = (25, 30, 35, 40, 50)


def manifest(path):
    hashes = {}
    for line in path.read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        hashes[PurePosixPath(filename).name] = digest
    if not hashes or any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in hashes.values()):
        raise ValueError(f"Invalid source manifest: {path}")
    return hashes


def audit_logs(directory, gpu, m, split, raw_rows):
    name, capability = GPUS[gpu]
    device_line = f"DEVICE {name} cc={capability} warmup=20 timed=1000 seed=1"
    with (directory / "raw.csv").open() as stream:
        expected_rows = Counter(tuple(row.values()) for row in csv.DictReader(stream))
    inputs = {}
    observed_rows = Counter()
    versions = set()
    with tarfile.open(directory / "logs.tar.gz") as logs:
        for entry in logs:
            filename = PurePosixPath(entry.name).name
            case = re.fullmatch(r"n(\d+)_s(\d+)\.log", filename)
            if not case or not entry.isfile():
                continue
            n, sparsity = map(int, case.groups())
            lines = logs.extractfile(entry).read().decode().splitlines()
            shape = f"INPUT m={m} k=8192 n={n} sparsity={sparsity} split_k={split} seed=1"
            fingerprint = [line.split()[-2:] for line in lines if line.startswith(shape + " ")]
            library = [line for line in lines if line.startswith("CUBLAS version=")]
            if len(fingerprint) != 1 or len(library) != 1 or device_line not in lines:
                raise ValueError(f"{directory}/{filename}: device, shape, input fingerprint or cuBLAS evidence missing")
            if (m, n, sparsity) in inputs:
                raise ValueError(f"Duplicate case {filename}")
            if not re.fullmatch(r"a_fnv64=[0-9a-f]{16} b_fnv64=[0-9a-f]{16}", " ".join(fingerprint[0])):
                raise ValueError(f"Invalid input hashes in {filename}")
            inputs[m, n, sparsity] = tuple(fingerprint[0])
            versions.add(library[0])
            for line in lines:
                if line.startswith("RESULT,"):
                    observed_rows[tuple(line.split(",")[1:])] += 1
    if observed_rows != expected_rows or len(versions) != 1:
        raise ValueError(f"{directory}: raw timing rows differ from case logs or cuBLAS versions disagree")
    if set(inputs) != {(m, row["n"], row["sparsity"]) for row in raw_rows}:
        raise ValueError(f"{directory}: missing or unexpected case logs")
    return inputs, versions.pop()


def parity(rows):
    ratios = [(row["sparsity"], row["speedup"]) for row in sorted(rows, key=lambda r: r["sparsity"])]
    first = next((i for i, (_, speed) in enumerate(ratios) if speed > 1), None)
    if first is None:
        return "no sampled lead"
    if first == 0:
        return f"leads at {ratios[0][0]}%"
    return f"{ratios[first-1][0]}-{ratios[first][0]}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=GPUS, help="audit a completed device independently")
    parser.add_argument("--output-dir", type=Path, help="directory for derived CSVs")
    args = parser.parse_args()
    output_dir = (args.output_dir or HERE).resolve()
    if args.gpu and output_dir == HERE:
        parser.error("Choose a separate output directory for a single-device audit.")
    output_dir.mkdir(exist_ok=True, parents=True)
    regular, sensitivity, parity_rows = [], [], []
    input_hashes = {}
    library_versions = {}
    reference = manifest(HERE.parent / "near30/evidence/upstream-sources.sha256")
    for gpu in ([args.gpu] if args.gpu else GPUS):
        for m, split in SHAPES:
            suffix = "_split4" if split == 4 else ""
            folder = HERE / "results" / f"{gpu}_m{m}{suffix}"
            if manifest(folder / "upstream-sources.sha256") != reference:
                raise ValueError(f"{folder}: upstream code mismatch")
            raw = list(read_records(folder / "raw.csv"))
            levels = SENSITIVITY_LEVELS if split == 4 else SPARSITIES
            tokens = (16,) if split == 4 else TOKEN_COUNTS
            summary = summarize_grid(raw, levels, REPEATS, tokens, m)
            fingerprints, version = audit_logs(folder, gpu, m, split, raw)
            if library_versions.setdefault(gpu, version) != version:
                raise ValueError(f"cuBLAS version changed on {gpu}")
            for config, hashes in fingerprints.items():
                if input_hashes.setdefault(config, hashes) != hashes:
                    raise ValueError(f"Platform or split factor changed actual matrix bytes at {config}")
            by_tokens = defaultdict(list)
            for row in summary:
                annotated = {"gpu": gpu, "m": m, "k": 8192, "split_k": split, **row}
                (sensitivity if split == 4 else regular).append(annotated)
                by_tokens[row["n"]].append(row)
            for n, series in by_tokens.items():
                point = next(row for row in series if row["sparsity"] == 30)
                pairs = [r for r in raw if r["n"] == n and r["sparsity"] == 30]
                parity_rows.append({
                    "gpu": gpu, "m": m, "k": 8192, "n": n, "split_k": split,
                    "spinfer_us_at30": 1000 * point["spinfer_ms"],
                    "cublas_us_at30": 1000 * point["cublas_ms"],
                    "paired_speedup_at30": point["speedup"],
                    "min_ratio_at30": point["min_speedup"], "max_ratio_at30": point["max_speedup"],
                    "spinfer_wins_at30_out_of_5": sum(r["cublas_ms"] > r["spinfer_ms"] for r in pairs),
                    "first_sampled_lead": parity(series),
                })
    write_summary(output_dir / "summary.csv", regular)
    write_summary(output_dir / "splitk4.csv", sensitivity)
    write_summary(output_dir / "comparisons_30.csv", parity_rows)
    print(f"Verified {len(regular)} primary and {len(sensitivity)} sensitivity cells, five pairs per cell.")
    print("Input fingerprints agree across all matched runs in this audit.", library_versions)


if __name__ == "__main__":
    main()

