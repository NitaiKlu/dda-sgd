"""Plot saved results without rerunning optimization."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .run import stem


def set_error_limits(axis, means: list[np.ndarray]) -> None:
    """Keep uncertainty bands crossing zero from distorting logarithmic axes."""
    if means:
        values = np.concatenate([np.atleast_1d(mean) for mean in means])
        positive = values[np.isfinite(values) & (values > 0)]
        if positive.size:
            axis.set_ylim(positive.min() / 3, positive.max() * 3)


def plot(output: Path) -> list[Path]:
    metadata = json.loads((output / "config.json").read_text())
    config = metadata["config"]
    algorithm = metadata.get("algorithm", "DSGD")
    state = "x" if algorithm == "DAT-SGD" else "w"
    with (output / "summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    scenarios = [(noise, heterogeneity) for noise in config["noise_variances"]
                 for heterogeneity in config["heterogeneity_variances"]]
    columns = min(2, len(scenarios))
    nrows = (len(scenarios) + columns - 1) // columns
    colors = {"ring": "tab:blue", "torus": "tab:orange", "torus_unique": "tab:orange", "exponential": "tab:green", "static_exponential": "tab:purple"}
    figure, axes = plt.subplots(nrows, columns, figsize=(6 * columns, 4 * nrows), squeeze=False)
    for axis, (noise, heterogeneity) in zip(axes.flat, scenarios):
        plotted_means = []
        for topology in config["topologies"]:
            selected = sorted((row for row in rows if row["topology"] == topology
                               and float(row["noise_variance"]) == noise
                               and float(row["heterogeneity_variance"]) == heterogeneity
                               and row["status"] == "ok"), key=lambda row: int(row["workers"]))
            plotted_means.append(np.asarray([float(row["mean_final_error"]) for row in selected]))
            axis.errorbar([int(row["workers"]) for row in selected],
                          [float(row["mean_final_error"]) for row in selected],
                          yerr=[float(row["std_final_error"]) for row in selected],
                          marker="o", capsize=3, label=f"{algorithm} ({topology})", color=colors[topology])
        axis.set(yscale="log", xlabel="Number of workers (M)",
                 ylabel=rf"Mean local squared error: $M^{{-1}}\sum_i\|{state}_i-x^*\|^2$",
                 title=rf"$\sigma^2={noise:g},\ \zeta^2={heterogeneity:g}$")
        axis.set_xticks(config["workers"])
        set_error_limits(axis, plotted_means)
        axis.grid(alpha=0.25)
        axis.legend()
    for axis in list(axes.flat)[len(scenarios):]:
        axis.set_visible(False)
    figure.suptitle(f"{algorithm} · {config['iterations']:,} iterations · mean ± sample SD over seeds")
    figure.tight_layout()
    paths = [output / "final_error.png"]
    figure.savefig(paths[-1], dpi=180)
    plt.close(figure)

    for topology in config["topologies"]:
        figure, axes = plt.subplots(nrows, columns, figsize=(6 * columns, 4 * nrows), squeeze=False)
        for axis, (noise, heterogeneity) in zip(axes.flat, scenarios):
            plotted_means = []
            for workers in config["workers"]:
                matches = [row for row in rows if row["topology"] == topology
                           and int(row["workers"]) == workers
                           and float(row["noise_variance"]) == noise
                           and float(row["heterogeneity_variance"]) == heterogeneity
                           and row["status"] == "ok"]
                if not matches:
                    continue
                rate = float(matches[0]["learning_rate"])
                curves = []
                for seed in config["seeds"]:
                    path = output / "trials" / (stem(workers, noise, heterogeneity, topology, seed) + ".npz")
                    with np.load(path) as trial:
                        index = int(np.flatnonzero(trial["learning_rates"] == rate)[0])
                        curves.append(trial["error"][index])
                        steps = trial["steps"].copy()
                curves = np.asarray(curves)
                mean = curves.mean(axis=0)
                std = curves.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
                positive = steps > 0
                plotted_means.append(mean[positive])
                line, = axis.plot(steps[positive], mean[positive], label=f"M={workers}, η={rate:g}")
                axis.fill_between(steps[positive], np.maximum(mean[positive] - std[positive], np.finfo(float).tiny),
                                  mean[positive] + std[positive], color=line.get_color(), alpha=0.12)
            axis.set(xscale="log", yscale="log", xlabel="Iterations", ylabel="Mean local squared error",
                     title=rf"$\sigma^2={noise:g},\ \zeta^2={heterogeneity:g}$")
            set_error_limits(axis, plotted_means)
            axis.grid(alpha=0.25)
            axis.legend(fontsize="small")
        for axis in list(axes.flat)[len(scenarios):]:
            axis.set_visible(False)
        figure.suptitle(f"{algorithm} ({topology}) · selected learning rates · mean ± sample SD")
        figure.tight_layout()
        paths.append(output / f"convergence_{topology}.png")
        figure.savefig(paths[-1], dpi=180)
        plt.close(figure)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for path in plot(args.output):
        print(path.resolve())


if __name__ == "__main__":
    main()
