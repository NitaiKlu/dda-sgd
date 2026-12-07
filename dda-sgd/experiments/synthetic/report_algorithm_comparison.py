"""Honest final-error comparison of fixed-momentum DDA-SGD, DAT-SGD and DSGD."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .run import write_csv


MATCHED_BLOCKS = (1, 5, 10, 50, 100, 500, 1000, 5000)
WORKERS = (4, 9, 25, 49, 100)
TOPOLOGIES = ("ring", "torus_unique", "exponential")
LABELS = {"ring": "Ring", "torus_unique": "Torus", "exponential": "One-peer exponential"}


def read_rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def report(results, output):
    output.mkdir(parents=True, exist_ok=True)
    paired = {(int(row["workers"]), row["topology"], float(row["noise_variance"]), float(row["heterogeneity_variance"])): row
              for row in read_rows(results / "dda_simple_comparison/paired_comparison.csv")}
    dat = {(int(row["workers"]), row["topology"], float(row["noise_variance"]), float(row["heterogeneity_variance"])): row
           for row in read_rows(results / "dat_sgd_normal/summary.csv") if row["topology"] in TOPOLOGIES}
    dsgd_exp = {(int(row["workers"]), row["topology"], float(row["noise_variance"]), float(row["heterogeneity_variance"])): row
                for row in read_rows(results / "dsgd_exponential_shared/summary.csv")}
    per_block = read_rows(results / "dda_b_dense/best_per_block.csv")
    dense = {}
    for row in per_block:
        key = (int(row["workers"]), row["topology"], float(row["noise_variance"]), float(row["heterogeneity_variance"]))
        dense.setdefault(key, []).append(row)

    rows = []
    for topology in TOPOLOGIES:
        for workers in WORKERS:
            for noise in (1.0, 10.0):
                for heterogeneity in (1.0, 10.0):
                    key = (workers, topology, noise, heterogeneity)
                    choices = dense[key]
                    matched = min((row for row in choices if int(row["block_length"]) in MATCHED_BLOCKS),
                                  key=lambda row: float(row["mean_final_error"]))
                    fullest = min(choices, key=lambda row: float(row["mean_final_error"]))
                    if topology == "exponential":
                        dsgd = dsgd_exp[key]
                        dda_error = float(matched["mean_final_error"])
                        dda_block = int(matched["block_length"])
                        dda_rate = float(matched["learning_rate"])
                        dsgd_error = float(dsgd["mean_final_error"])
                        dsgd_rate = float(dsgd["learning_rate"])
                    else:
                        base = paired[key]
                        dda_error = float(base["dda_error"])
                        dda_block = int(base["dda_block_length"])
                        dda_rate = float(base["dda_learning_rate"])
                        dsgd_error = float(base["dsgd_error"])
                        dsgd_rate = float(base["dsgd_learning_rate"])
                    dat_row = dat[key]
                    dat_error = float(dat_row["mean_final_error"])
                    rows.append({
                        "workers": workers, "topology": topology,
                        "noise_variance": noise, "heterogeneity_variance": heterogeneity,
                        "dda_error": dda_error, "dda_block_length": dda_block, "dda_learning_rate": dda_rate,
                        "dda_dense_error": float(fullest["mean_final_error"]),
                        "dda_dense_block_length": int(fullest["block_length"]),
                        "dsgd_error": dsgd_error, "dsgd_learning_rate": dsgd_rate,
                        "dat_error": dat_error, "dat_learning_rate": float(dat_row["learning_rate"]),
                        "dsgd_over_dda": dsgd_error / dda_error, "dat_over_dda": dat_error / dda_error,
                    })
    write_csv(output / "comparison.csv", rows)

    figure, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), sharey=True)
    for axis, topology in zip(axes, TOPOLOGIES):
        selected = [row for row in rows if row["topology"] == topology and row["noise_variance"] == 1 and row["heterogeneity_variance"] == 1]
        selected.sort(key=lambda row: row["workers"])
        x = [row["workers"] for row in selected]
        axis.loglog(x, [row["dda_error"] for row in selected], "o-", label="DDA-SGD")
        axis.loglog(x, [row["dat_error"] for row in selected], "s--", label="DAT-SGD")
        axis.loglog(x, [row["dsgd_error"] for row in selected], "^:", label="DSGD")
        axis.set_title(LABELS[topology])
        axis.set_xlabel("Workers M")
        axis.set_xticks(WORKERS, [str(m) for m in WORKERS])
        axis.grid(True, which="both", alpha=.25)
    axes[0].set_ylabel("Mean final local squared error")
    axes[0].legend(fontsize=8)
    figure.suptitle("σ² = ζ² = 1, 100,000 rounds, shared initialization, seeds 0–2", y=1.03)
    figure.tight_layout()
    figure.savefig(output / "comparison_final_error.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    lines = ["# Algorithm comparison at the matched tuning budget", "",
             "DDA-SGD on ring and torus uses the block length already selected from B ∈ {1, 5, 10, 50, 100, 500, 1000, 5000}. "
             "On the exponential graph the same eight lengths are searched. "
             "The dense 20-point grid is reported separately as `dda_dense_error` and is not the curve in the figure. "
             "Each baseline selects one learning rate from the same seven rates. "
             "DSGD returns its last iterate, DAT-SGD its averaged query, and DDA-SGD its mixed primal.",
             "",
             "## σ² = ζ² = 1", "",
             "| Workers | Graph | DDA B | DDA error | DSGD error | DAT error | DSGD / DDA | DAT / DDA |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        if (row["noise_variance"], row["heterogeneity_variance"]) != (1.0, 1.0):
            continue
        lines.append("| {workers} | {topology} | {dda_block_length} | {dda_error:.4g} | {dsgd_error:.4g} | {dat_error:.4g} | {dsgd_over_dda:.3g} | {dat_over_dda:.3g} |".format(**row))
    lines += ["", "Ratios above one favor DDA-SGD. All four variance pairs are in [comparison.csv](comparison.csv).", "",
              "![Final error](comparison_final_error.png)", ""]
    (output / "COMPARISON.md").write_text("\n".join(lines))
    return {"rows": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiments/synthetic/results"))
    parser.add_argument("--output", type=Path, default=Path("experiments/synthetic/results/dda_b_dense"))
    args = parser.parse_args()
    print(json.dumps(report(args.results, args.output), indent=2))


if __name__ == "__main__":
    main()
