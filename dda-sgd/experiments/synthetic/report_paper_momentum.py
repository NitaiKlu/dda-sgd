"""Compare the theorem momentum schedule with the constant-momentum block sweep."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .run import write_csv


GRID = (1, 2, 4, 5, 10, 16, 20, 25, 50, 100, 200, 250, 400, 500, 625, 1000, 1250, 2000, 2500, 5000)
RATES = (0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1)
SEEDS = (0, 1, 2)
WORKERS = (4, 9, 25, 49, 100)
TOPOLOGIES = ("ring", "torus_unique", "exponential")
LABELS = {"ring": "Ring", "torus_unique": "Torus", "exponential": "One-peer exponential"}


def read_rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def best_rows(paths):
    grouped = defaultdict(list)
    for path in paths:
        for row in read_rows(path):
            grouped[(int(row["workers"]), row["topology"], float(row["noise_variance"]),
                     float(row["heterogeneity_variance"]), int(row["block_length"]),
                     float(row["learning_rate"]))].append((int(row["seed"]), float(row["final_error"])))
    rows = []
    for workers in WORKERS:
        for topology in TOPOLOGIES:
            for noise in (1.0, 10.0):
                for heterogeneity in (1.0, 10.0):
                    choices = []
                    for block in GRID:
                        rate_choices = []
                        for rate in RATES:
                            entries = grouped[(workers, topology, noise, heterogeneity, block, rate)]
                            seeds = sorted(seed for seed, _ in entries)
                            if seeds != list(SEEDS):
                                raise ValueError(f"incomplete paper grid at {(workers, topology, noise, heterogeneity, block, rate)}")
                            errors = np.asarray([error for _, error in sorted(entries)], dtype=float)
                            rate_choices.append((float(np.mean(errors)), rate))
                        error, rate = min(rate_choices, key=lambda item: item[0])
                        rows.append({"workers": workers, "topology": topology, "noise_variance": noise,
                                     "heterogeneity_variance": heterogeneity, "block_length": block,
                                     "learning_rate": rate, "mean_final_error": error})
                        choices.append((error, block, rate))
                    best_error, best_block, best_rate = min(choices, key=lambda item: item[0])
                    for row in rows:
                        if (row["workers"], row["topology"], row["noise_variance"], row["heterogeneity_variance"]) == (
                                workers, topology, noise, heterogeneity):
                            row["selected_block_length"] = best_block if np.isfinite(best_error) else ""
                            row["selected_learning_rate"] = best_rate if np.isfinite(best_error) else ""
                            row["selected_error"] = best_error
    return rows


def plot(paper, constant, output):
    paper_lookup = {(row["workers"], row["topology"], row["noise_variance"], row["heterogeneity_variance"],
                     row["block_length"]): row for row in paper}
    constant_lookup = {(int(row["workers"]), row["topology"], float(row["noise_variance"]),
                        float(row["heterogeneity_variance"]), int(row["block_length"])): row
                       for row in constant}
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), sharey=True)
    for axis, topology in zip(axes, TOPOLOGIES):
        for workers, color in zip(WORKERS, plt.rcParams["axes.prop_cycle"].by_key()["color"]):
            paper_values = np.asarray([paper_lookup[(workers, topology, 1.0, 1.0, block)]["mean_final_error"] for block in GRID])
            constant_values = np.asarray([float(constant_lookup[(workers, topology, 1.0, 1.0, block)]["mean_final_error"])
                                          for block in GRID])
            paper_plot = np.where(np.isfinite(paper_values) & (paper_values <= 1000), paper_values, np.nan)
            constant_plot = np.where(np.isfinite(constant_values) & (constant_values <= 1000), constant_values, np.nan)
            axis.loglog(GRID, constant_plot, ":", color=color, alpha=.9)
            axis.loglog(GRID, paper_plot, "o-", color=color, markersize=3.2, label=f"M={workers}")
        axis.set_title(LABELS[topology])
        axis.set_xlabel("Block length B")
        axis.set_ylim(1e-10, 1e4)
        axis.grid(True, which="both", alpha=.25)
    axes[0].set_ylabel("Mean final local squared error")
    axes[0].legend(fontsize=8)
    figure.suptitle("Solid: theorem momenta. Dotted: constant momenta 0.9.\nσ² = ζ² = 1; best learning rate at each B", y=1.08)
    figure.tight_layout()
    figure.savefig(output / "paper_vs_constant.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_report(paper, output):
    selected = {}
    lookup = {}
    for row in paper:
        key = (row["workers"], row["topology"], row["noise_variance"], row["heterogeneity_variance"])
        selected[key] = row
        lookup[(*key, row["block_length"])] = row
    lines = [
        "# Theorem-momentum block-length sweep",
        "",
        "Gossip momentum is β_g = (1−√(ρ/2))/(1+√(ρ/2)), with ρ = 1−λ₂(P). "
        "Optimization momentum is m_0 = 0 and m_t = (t−1)/(t+2), with θ_t = 2/(t+2). "
        "The searched η is the effective primal step, and the dual step is η/θ_t. "
        "This is not the theorem's 1/(128L) step-size schedule. "
        "For the one-peer exponential graph, ρ is the gap of the symmetric part of the offset-1 matrix.",
        "",
        "Tables are σ²=ζ²=1. All four variance pairs are in [best_per_block.csv](best_per_block.csv).",
        "",
    ]
    for topology in TOPOLOGIES:
        lines += [f"## {topology}, σ²=ζ²=1", "",
                  "| Workers | " + " | ".join(f"B={block}" for block in GRID) + " | Selected B |",
                  "| --- | " + " | ".join(["---"] * len(GRID)) + " | --- |"]
        for workers in WORKERS:
            values = []
            for block in GRID:
                value = lookup[(workers, topology, 1.0, 1.0, block)]["mean_final_error"]
                values.append("inf" if not np.isfinite(value) else f"{value:.4g}")
            chosen = selected[(workers, topology, 1.0, 1.0)]["selected_block_length"]
            lines.append(f"| {workers} | " + " | ".join(values) + f" | {chosen} |")
        lines.append("")
    lines += ["![Theorem versus constant momentum](paper_vs_constant.png)", ""]
    (output / "PAPER_MOMENTUM.md").write_text("\n".join(lines))


def report(results, output):
    output.mkdir(parents=True, exist_ok=True)
    paper = best_rows([
        results / "dda_b_paper_symmetric/candidates.csv",
        results / "dda_b_paper_exponential/candidates.csv",
    ])
    write_csv(output / "best_per_block.csv", paper)
    constant = read_rows(results / "dda_b_dense/best_per_block.csv")
    plot(paper, constant, output)
    write_report(paper, output)
    counts = defaultdict(int)
    seen = set()
    for row in paper:
        key = (row["topology"], row["workers"], row["noise_variance"], row["heterogeneity_variance"])
        if key in seen:
            continue
        seen.add(key)
        counts[row["topology"], row["selected_block_length"]] += 1
    return {"rows": len(paper), "selected": {f"{name}:{block}": count for (name, block), count in sorted(counts.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiments/synthetic/results"))
    parser.add_argument("--output", type=Path, default=Path("experiments/synthetic/results/dda_b_paper"))
    args = parser.parse_args()
    print(json.dumps(report(args.results, args.output), indent=2))


if __name__ == "__main__":
    main()
