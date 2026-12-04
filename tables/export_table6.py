"""Export the measurements used in manuscript Table 6 from the two source CSVs."""

import csv
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    data = here.parent / "benchmarks" / "exp2c_ozimmu"
    with (data / "results_ozimmu.csv").open(newline="") as stream:
        errors = {
            row["slices"]: row["rel_fro_error"]
            for row in csv.DictReader(stream) if row["regime"] == "narrow"
        }
    with (data / "results_ozimmu_energy.csv").open(newline="") as stream:
        timed = {row["slices"]: row for row in csv.DictReader(stream)}

    fields = ["slices", "tflops", "rel_fro_error", "avg_W", "pJ_per_flop"]
    with (here / "table6.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for key in ["ref", "3", "4", "6", "8", "9", "12", "16"]:
            row = timed[key]
            writer.writerow({
                "slices": key,
                "tflops": row["tflops"],
                "rel_fro_error": "" if key == "ref" else errors[key],
                "avg_W": row["avg_W"],
                "pJ_per_flop": row["pJ_per_flop"],
            })


if __name__ == "__main__":
    main()
