"""Dense block-length sensitivity for fixed-momentum DDA-SGD on three graphs."""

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
VARIANCES = (1.0, 10.0)
TOPOLOGIES = ("ring", "torus_unique", "exponential")
LABELS = {"ring": "Ring", "torus_unique": "Torus", "exponential": "One-peer exponential"}


def read_rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def cell_key(row):
    return (int(row["workers"]), row["topology"], float(row["noise_variance"]),
            float(row["heterogeneity_variance"]), int(row["seed"]), int(row["block_length"]),
            float(row["learning_rate"]))


def absorb(table, rows, allowed_b, source, overlaps):
    for row in rows:
        block = int(row["block_length"])
        if block not in allowed_b or row["topology"] not in TOPOLOGIES:
            continue
        key = cell_key(row)
        error = float(row["final_error"])
        if key in table:
            previous, previous_source = table[key]
            scale = max(1.0, abs(previous), abs(error))
            if np.isfinite(previous) and np.isfinite(error):
                gap = abs(previous - error) / scale
            else:
                gap = 0.0 if np.isfinite(previous) == np.isfinite(error) else np.inf
            overlaps.append({"source": source, "previous_source": previous_source, "gap": gap, "key": key})
            if gap > 1e-8:
                raise ValueError(f"overlapping candidate disagrees: {key}")
            continue
        table[key] = (error, source)


def best_per_block(table):
    grouped = defaultdict(list)
    for (workers, topology, noise, heterogeneity, seed, block, rate), (error, source) in table.items():
        grouped[(workers, topology, noise, heterogeneity, block, rate)].append((seed, error, source))
    rows = []
    for workers in WORKERS:
        for topology in TOPOLOGIES:
            for noise in VARIANCES:
                for heterogeneity in VARIANCES:
                    choices = []
                    for block in GRID:
                        rate_choices = []
                        for rate in RATES:
                            entries = grouped[(workers, topology, noise, heterogeneity, block, rate)]
                            seeds = sorted(seed for seed, _, _ in entries)
                            if seeds != list(SEEDS):
                                raise ValueError(f"missing seeds for {(workers, topology, noise, heterogeneity, block, rate)}: {seeds}")
                            errors = np.asarray([error for _, error, _ in sorted(entries)], dtype=float)
                            rate_choices.append((float(np.mean(errors)), rate, errors))
                        error, rate, errors = min(rate_choices, key=lambda item: item[0])
                        scale = float(np.max(errors)) if errors.size else 0.0
                        std = float(np.std(errors / scale, ddof=1) * scale) if np.isfinite(error) and scale > 0 else 0.0
                        rows.append({
                            "workers": workers, "topology": topology,
                            "noise_variance": noise, "heterogeneity_variance": heterogeneity,
                            "block_length": block, "learning_rate": rate,
                            "mean_final_error": error, "std_final_error": std,
                            "status": "ok" if np.isfinite(error) else "all_rates_diverged"})
                        choices.append((error, block, rate))
                    best_error, best_block, best_rate = min(choices, key=lambda item: item[0])
                    for row in rows:
                        if (row["workers"], row["topology"], row["noise_variance"], row["heterogeneity_variance"]) == (
                                workers, topology, noise, heterogeneity):
                            row["selected_block_length"] = best_block if np.isfinite(best_error) else ""
                            row["selected_learning_rate"] = best_rate if np.isfinite(best_error) else ""
                            row["selected_error"] = best_error
    return rows


def plot(rows, output):
    lookup = {(row["workers"], row["topology"], row["noise_variance"], row["heterogeneity_variance"],
               row["block_length"]): row for row in rows}
    for topology in TOPOLOGIES:
        figure, axes = plt.subplots(2, 2, figsize=(11, 8), squeeze=False)
        for axis, (noise, heterogeneity) in zip(axes.flat, ((n, h) for n in VARIANCES for h in VARIANCES)):
            for index, workers in enumerate(WORKERS):
                values = np.asarray([lookup[(workers, topology, noise, heterogeneity, block)]["mean_final_error"]
                                     for block in GRID])
                plotted = np.where(np.isfinite(values) & (values <= 1000), values, np.nan)
                line, = axis.loglog(GRID, plotted, "o-", label=f"M={workers}", markersize=3.5)
                for marker, mask in (("^", np.isfinite(values) & (values > 1000)), ("x", ~np.isfinite(values))):
                    marker_x = np.asarray(GRID)[mask] * 10 ** (0.03 * (index - 2))
                    axis.scatter(marker_x, np.full(mask.sum(), 1000), marker=marker, color=line.get_color(), s=36)
            axis.set_title(f"σ²={noise:g}, ζ²={heterogeneity:g}")
            axis.set_xlabel("Block length B")
            axis.set_ylabel("Mean final local squared error")
            axis.set_ylim(1e-10, 1e4)
            axis.grid(True, which="both", alpha=.25)
            axis.legend(fontsize=8)
        figure.suptitle(f"{LABELS[topology]}: fixed-momentum DDA-SGD, best learning rate at each B\n"
                        "100,000 rounds; both momenta 0.9; mean of seeds 0–2\n"
                        "Symbols at error=1000: triangle = error > 1000; cross = all rates diverged")
        figure.tight_layout()
        figure.savefig(output / f"block_sensitivity_{topology}.png", dpi=180)
        plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    for axis, topology in zip(axes, TOPOLOGIES):
        for index, workers in enumerate(WORKERS):
            values = np.asarray([lookup[(workers, topology, 1.0, 1.0, block)]["mean_final_error"] for block in GRID])
            plotted = np.where(np.isfinite(values) & (values <= 1000), values, np.nan)
            line, = axis.loglog(GRID, plotted, "o-", label=f"M={workers}", markersize=3.5)
            for marker, mask in (("^", np.isfinite(values) & (values > 1000)), ("x", ~np.isfinite(values))):
                marker_x = np.asarray(GRID, dtype=float)[mask] * 10 ** (0.03 * (index - 2))
                axis.scatter(marker_x, np.full(int(mask.sum()), 1000), marker=marker, color=line.get_color(), s=28)
        axis.set_title(LABELS[topology])
        axis.set_xlabel("Block length B")
        axis.grid(True, which="both", alpha=.25)
        axis.set_ylim(1e-10, 1e4)
    axes[0].set_ylabel("Mean final local squared error")
    axes[0].legend(fontsize=8)
    figure.suptitle("DDA-SGD block-length sensitivity at σ² = ζ² = 1\n"
                    "Symbols at error = 1000: triangle = error > 1000; cross = all rates diverged", y=1.08)
    figure.tight_layout()
    figure.savefig(output / "block_sensitivity_main.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def format_error(value):
    if not np.isfinite(value):
        return "inf"
    return f"{value:.4g}"


def write_report(rows, output, overlap_count, max_overlap_gap):
    selected = {}
    for row in rows:
        selected[(row["workers"], row["topology"], row["noise_variance"], row["heterogeneity_variance"])] = (
            row["selected_block_length"], row["selected_learning_rate"], row["selected_error"])
    counts = {}
    for topology in TOPOLOGIES:
        counts[topology] = {}
        for block, _, _ in (selected[key] for key in selected if key[1] == topology):
            counts[topology][block] = counts[topology].get(block, 0) + 1
    lines = [
        "# Dense block-length sensitivity for fixed-momentum DDA-SGD",
        "",
        "Constant optimization momentum 0.9, averaging weight θ=0.1, gossip momentum 0.9 and gossip stepsize 0.5 are unchanged. "
        f"The block lengths are B={list(GRID)}. Each value divides the budget of 100,000 gradient samples and one-vector gossip rounds per worker. "
        "The learning rate is chosen separately at each B from the seven-rate grid, using the mean final local squared error on seeds 0–2. "
        "Ring and torus results at B ∈ {1, 4, 5, 10, 16, 50, 100, 500, 1000, 5000} are the archived grids. "
        "The remaining ring and torus lengths, and every exponential length, are new runs with the same initialization, data and noise streams.",
        "",
        "The one-peer exponential graph is the time-varying directed graph from the comparison protocol. "
        "It is outside the fixed symmetric gossip assumption of the theorem, and it is simulated round by round rather than with the cached symmetric operator.",
        "",
        f"Recomputed cells that already existed in an earlier partial grid agree with that grid; the largest relative gap on {overlap_count} overlapping cells is {max_overlap_gap:.3g}.",
        "",
        "Selected block lengths, counting all four variance pairs (20 configurations per graph):",
        "",
    ]
    for topology, tally in counts.items():
        lines.append(f"- {topology}: {dict(sorted(tally.items()))}")
    lines += ["", "The tables below are σ²=ζ²=1. All four variance pairs are in [best_per_block.csv](best_per_block.csv). "
              "Triangles and crosses in the figures follow the earlier block-length reports.", ""]
    lookup = {(row["workers"], row["topology"], row["noise_variance"], row["heterogeneity_variance"], row["block_length"]): row
              for row in rows}
    for topology in TOPOLOGIES:
        lines += [f"## {topology}, σ²=ζ²=1", "",
                  "| Workers | " + " | ".join(f"B={block}" for block in GRID) + " | Selected B |",
                  "| --- | " + " | ".join(["---"] * len(GRID)) + " | --- |"]
        for workers in WORKERS:
            values = [format_error(lookup[(workers, topology, 1.0, 1.0, block)]["mean_final_error"]) for block in GRID]
            chosen = selected[(workers, topology, 1.0, 1.0)][0]
            lines.append(f"| {workers} | " + " | ".join(values) + f" | {chosen} |")
        lines.append("")
    lines += [
        "![Main setting](block_sensitivity_main.png)", "",
        "![Ring](block_sensitivity_ring.png)", "",
        "![Torus](block_sensitivity_torus_unique.png)", "",
        "![Exponential](block_sensitivity_exponential.png)", "",
    ]
    (output / "BLOCK_SENSITIVITY.md").write_text("\n".join(lines))
    return counts


def report(root, output):
    output.mkdir(parents=True, exist_ok=True)
    table, overlaps = {}, []
    absorb(table, read_rows(root / "dda_m09_simple_grid/candidates.csv"),
           {1, 5, 10, 50, 100, 500, 1000, 5000}, "dda_m09_simple_grid", overlaps)
    absorb(table, read_rows(root / "dda_m09_full/candidates.csv"),
           {4, 16}, "dda_m09_full", overlaps)
    absorb(table, read_rows(root / "dda_b_dense_symmetric/candidates.csv"),
           set(GRID), "dda_b_dense_symmetric", overlaps)
    absorb(table, read_rows(root / "dda_b_dense_exponential/candidates.csv"),
           set(GRID), "dda_b_dense_exponential", overlaps)
    # The partial B=20/2000 grid is a check, not a source: the complete new run supplies those cells.
    partial = {}
    absorb(partial, read_rows(root / "dda_m09_grid_1_5_20_100_500_2000/candidates.csv"),
           {20, 2000}, "partial", [])
    checked = 0
    max_gap = 0.0
    for key, (error, _) in partial.items():
        if key not in table:
            continue
        current, _ = table[key]
        scale = max(1.0, abs(current), abs(error))
        gap = 0.0 if (not np.isfinite(current) and not np.isfinite(error)) else abs(current - error) / scale
        max_gap = max(max_gap, gap)
        checked += 1
        if gap > 1e-8:
            raise ValueError(f"new run disagrees with the partial archived grid at {key}: {current} vs {error}")
    rows = best_per_block(table)
    write_csv(output / "best_per_block.csv", rows)
    plot(rows, output)
    counts = write_report(rows, output, checked, max_gap)
    audit = {"grid": list(GRID), "overlapping_partial_cells": checked, "max_relative_gap": max_gap,
             "selected_block_counts": {name: dict(sorted(tally.items())) for name, tally in counts.items()},
             "rows": len(rows)}
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiments/synthetic/results"))
    parser.add_argument("--output", type=Path, default=Path("experiments/synthetic/results/dda_b_dense"))
    args = parser.parse_args()
    print(json.dumps(report(args.results, args.output), indent=2))


if __name__ == "__main__":
    main()
