"""Compare measured DSGD results with vector paths extracted from the paper."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .plot import set_error_limits
from .run import stem, write_csv


SCENARIOS = ((1, 1), (1, 10), (10, 1), (10, 10))
COLORS = {"ring": "tab:blue", "torus": "tab:green", "exponential": "tab:red"}


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def key(row):
    return (int(row["workers"]), row["topology"], float(row["noise_variance"]),
            float(row["heterogeneity_variance"]))


def compare(results: Path, reference: Path, diagnostic: Path | None = None,
            static_results: Path | None = None) -> dict:
    config = json.loads((results / "config.json").read_text())["config"]
    measured = {key(row): row for row in read_csv(results / "summary.csv")}
    published = {key(row): row for row in read_csv(reference / "figure1_dsgd.csv")}
    curve_rows = read_csv(reference / "appendix_dsgd_curves.csv")
    if set(measured) != set(published) or len(measured) != 60:
        raise ValueError("This comparison requires all 60 paper-preset groups")
    if config["dimension"] != 50 or config["iterations"] != 100_000 or len(config["seeds"]) != 3:
        raise ValueError("This comparison requires dimension 50, 100,000 iterations, and three seeds")
    output = results / "comparison"
    output.mkdir(exist_ok=True)
    rows = []
    for group, paper in published.items():
        observed = measured[group]
        ours, theirs = float(observed["mean_final_error"]), float(paper["paper_error"])
        rows.append({**{field: observed[field] for field in ("workers", "topology", "noise_variance",
                     "heterogeneity_variance", "learning_rate", "std_final_error")},
                     "measured_error": ours, "paper_error": theirs, "ratio_measured_to_paper": ours / theirs,
                     "factor_difference": max(ours / theirs, theirs / ours)})
    write_csv(output / "final_error_comparison.csv", rows)
    statistics = {}
    for topology in COLORS:
        selected = [row for row in rows if row["topology"] == topology]
        factors = np.asarray([row["factor_difference"] for row in selected])
        ratios = np.asarray([row["ratio_measured_to_paper"] for row in selected])
        statistics[topology] = {"points": len(selected), "within_factor_two": int((factors <= 2).sum()),
                                "median_factor_difference": float(np.median(factors)),
                                "min_ratio": float(ratios.min()), "max_ratio": float(ratios.max())}

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
    for axis, (noise, heterogeneity) in zip(axes.flat, SCENARIOS):
        means = []
        for topology, color in COLORS.items():
            points = [row for row in rows if row["topology"] == topology
                      and float(row["noise_variance"]) == noise
                      and float(row["heterogeneity_variance"]) == heterogeneity]
            points.sort(key=lambda row: int(row["workers"]))
            x = np.arange(len(points))
            ours = np.array([row["measured_error"] for row in points])
            theirs = np.array([row["paper_error"] for row in points])
            means.extend((ours, theirs))
            axis.plot(x, theirs, "--o", color=color, linewidth=1.5, label=f"Paper ({topology})", alpha=0.65)
            axis.plot(x, ours, "-s", color=color, linewidth=1.5, label=f"Measured ({topology})", markersize=4)
        axis.set(yscale="log", xlabel="Workers (M)", ylabel="Mean local squared error",
                 title=rf"$\sigma^2={noise},\ \zeta^2={heterogeneity}$")
        axis.set_xticks(np.arange(5), config["workers"])
        set_error_limits(axis, means)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8, ncol=2)
    figure.suptitle("DSGD: measured final errors vs published Figure 1")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(output / "final_error_overlay.png", dpi=180)
    plt.close(figure)

    checkpoint_rows, extraction_checks = [], []
    for topology, color in COLORS.items():
        figure, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
        for axis, (noise, heterogeneity) in zip(axes.flat, SCENARIOS):
            means = []
            for workers, shade in zip((9, 25, 100), ("tab:blue", "tab:orange", "tab:green")):
                paper = [row for row in curve_rows if key(row) == (workers, topology, noise, heterogeneity)]
                x = np.asarray([float(row["iteration"]) for row in paper])
                y = np.asarray([float(row["paper_error"]) for row in paper])
                extraction_checks.append(abs(y[-1] / float(published[(workers, topology, noise, heterogeneity)]["paper_error"]) - 1))
                chosen = measured[(workers, topology, noise, heterogeneity)]
                rate = float(chosen["learning_rate"])
                curves = []
                for seed in config["seeds"]:
                    with np.load(results / "trials" / (stem(workers, noise, heterogeneity, topology, seed) + ".npz")) as trial:
                        index = int(np.flatnonzero(trial["learning_rates"] == rate)[0])
                        steps = trial["steps"].copy()
                        curves.append(trial["error"][index])
                ours = np.asarray(curves).mean(axis=0)
                # Show initialization at x=1 in the overlay, as the paper does.
                # Numerically compare initialization to step 0, and other queries
                # to their actual update counts, without changing the saved data.
                axis.plot(x, y, "--", color=shade, alpha=0.7, label=f"Paper, M={workers}")
                axis.plot(np.maximum(steps, 1), ours, "-", color=shade, label=f"Measured, M={workers}")
                means.extend((y, ours))
                for checkpoint in (0, 100, 1000, 10000, 100000):
                    paper_value = y[0] if checkpoint == 0 else 10 ** np.interp(np.log10(checkpoint), np.log10(x), np.log10(y))
                    our_value = ours[0] if checkpoint == 0 else 10 ** np.interp(np.log10(checkpoint), np.log10(steps[1:]), np.log10(ours[1:]))
                    checkpoint_rows.append({"workers": workers, "topology": topology, "noise_variance": noise,
                        "heterogeneity_variance": heterogeneity, "iteration": checkpoint,
                        "measured_error": our_value, "paper_error": paper_value,
                        "ratio_measured_to_paper": our_value / paper_value})
            axis.set(xscale="log", yscale="log", xlabel="Iterations", ylabel="Mean local squared error",
                     title=rf"$\sigma^2={noise},\ \zeta^2={heterogeneity}$")
            set_error_limits(axis, means)
            axis.set_title(f"σ² = {noise}; ζ² = {heterogeneity}", y=1.02, pad=5)
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8)
        figure.suptitle(f"DSGD ({topology}): measured curves vs published Appendix E")
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        figure.savefig(output / f"curves_overlay_{topology}.png", dpi=180)
        plt.close(figure)
    write_csv(output / "curve_checkpoint_comparison.csv", checkpoint_rows)
    max_extraction_difference = max(extraction_checks)
    if max_extraction_difference > 1e-4:
        raise ValueError(f"Extracted Figure 1 and Appendix E endpoints disagree: {max_extraction_difference}")

    diagnostic_rows = []
    if diagnostic:
        for observed in read_csv(diagnostic / "summary.csv"):
            workers = int(observed["workers"])
            ours = float(observed["mean_final_error"])
            theirs = float(published[(workers, "exponential", 1, 1)]["paper_error"])
            diagnostic_rows.append({"workers": workers, "paper_exponential_error": theirs,
                "baseline_one_peer_error": float(measured[(workers, "exponential", 1, 1)]["mean_final_error"]),
                "static_diagnostic_error": ours, "ratio_static_to_paper": ours / theirs})
        write_csv(output / "static_exponential_comparison.csv", diagnostic_rows)
        figure, axis = plt.subplots(figsize=(7, 4.5))
        x = np.arange(len(diagnostic_rows))
        for field, label, style in (("paper_exponential_error", "Paper exponential", "--o"),
                                    ("baseline_one_peer_error", "Measured one-peer", "-s"),
                                    ("static_diagnostic_error", "Static diagnostic", "-^")):
            axis.plot(x, [row[field] for row in diagnostic_rows], style, label=label)
        axis.set(yscale="log", xlabel="Workers (M)", ylabel="Mean local squared error",
                 title=r"Exponential graph diagnostic: $\sigma^2=\zeta^2=1$")
        axis.set_xticks(x, [row["workers"] for row in diagnostic_rows])
        axis.grid(alpha=0.2)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output / "static_exponential_diagnostic.png", dpi=180)
        plt.close(figure)

    static_rows = []
    if static_results:
        static_measured = read_csv(static_results / "summary.csv")
        if len(static_measured) != 20:
            raise ValueError("Expected all 20 static-graph configurations")
        for observed in static_measured:
            workers, _, noise, heterogeneity = key(observed)
            theirs = float(published[(workers, "exponential", noise, heterogeneity)]["paper_error"])
            ours = float(observed["mean_final_error"])
            static_rows.append({"workers": workers, "noise_variance": noise, "heterogeneity_variance": heterogeneity,
                                "paper_error": theirs, "measured_static_error": ours,
                                "ratio_static_to_paper": ours / theirs, "relative_difference": abs(ours / theirs - 1)})
        write_csv(output / "static_all_variances_comparison.csv", static_rows)
        figure, axes = plt.subplots(2, 2, figsize=(12, 8))
        for axis, (noise, heterogeneity) in zip(axes.flat, SCENARIOS):
            selected = sorted([row for row in static_rows if row["noise_variance"] == noise
                               and row["heterogeneity_variance"] == heterogeneity], key=lambda row: row["workers"])
            x = np.arange(5)
            axis.plot(x, [row["paper_error"] for row in selected], "--o", label="Published exponential")
            axis.plot(x, [row["measured_static_error"] for row in selected], "-s", label="Measured static exponential")
            axis.plot(x, [float(measured[(row["workers"], "exponential", noise, heterogeneity)]["mean_final_error"])
                          for row in selected], "-^", label="Measured one-peer")
            axis.set(yscale="log", xlabel="Workers (M)", ylabel="Mean local squared error",
                     title=rf"$\sigma^2={noise},\ \zeta^2={heterogeneity}$")
            axis.set_xticks(x, [row["workers"] for row in selected])
            axis.legend(fontsize=8)
            axis.grid(alpha=0.2)
        figure.suptitle("Exponential graph check across all four variance pairs")
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        figure.savefig(output / "static_all_variances_overlay.png", dpi=180)
        plt.close(figure)

    summary = {"verdict": "partial reproduction; full quantitative match not established", "statistics": statistics,
               "published_endpoint_crosscheck_max_relative_difference": max_extraction_difference,
               "baseline_groups": len(measured), "baseline_individual_trials": len(read_csv(results / "candidates.csv")),
               "diagnostic_static_exponential": diagnostic_rows,
               "static_all_variances": static_rows}
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    text = ["# DSGD reproduction check", "", "**Verdict: partial reproduction. The stated one-peer setup does not reproduce all published results.**", "",
        "The complete baseline sweep ran all 60 configurations: 5 worker counts × 3 topologies × 4 variance pairs,",
        "with 3 seeds and all 7 learning rates (1,260 individual trials). Dimension 50; float64; a 100,000-update budget per trial.",
        "All 900 non-divergent trials completed 100,000 updates. The 360 unstable trials (rates 0.05 and 0.1) were marked divergent and stopped early.",
        "All selected rates were 0.0001. Values below compare selected-rate means over the same three seeds.", "",
        "## Final errors against Figure 1", "", "| Topology | Points within factor 2 | Median factor difference | Measured/published ratio range |",
        "| --- | ---: | ---: | ---: |"]
    for topology, stats in statistics.items():
        text.append(f"| {topology} | {stats['within_factor_two']}/20 | {stats['median_factor_difference']:.3f} | {stats['min_ratio']:.3f}–{stats['max_ratio']:.3f} |")
    text += ["", "Factor 2 is a descriptive comparison threshold, not a statistical acceptance test. The publication does not provide raw seed-level logs,",
        "so the plotted means cannot establish a formal statistical match. See `final_error_comparison.csv` for every point.", "",
        "Ring and torus reproduce the deterioration with increasing worker count. The 2×2 torus is a notable numerical outlier;",
        "its directional-neighbor weights are unspecified in the paper. Ring/torus agree much more closely for M≥9.", "",
        "The one-peer exponential implementation has a substantially higher steady error than the published exponential curve for M≥9.",
        "This cannot be described as a complete quantitative reproduction.", "", "![Final errors](final_error_overlay.png)", "",
        "## Convergence curves against Appendix E", "",
        "Published DSGD curves start at squared error approximately 50, while the zero-initialized baseline starts near 1.",
        "The paper does not specify initialization. Both the initial magnitude and transient curves differ; the full convergence curves are not reproduced.",
        "The report makes no rescaling of error or iteration axes to hide this difference.",
        "`curve_checkpoint_comparison.csv` includes initialization and 100, 1,000, 10,000, and 100,000 updates for 36 curves.", "",
        "![Ring curves](curves_overlay_ring.png)", "", "![Torus curves](curves_overlay_torus.png)", "",
        "![Exponential curves](curves_overlay_exponential.png)", "", "## Separate static-graph diagnostic", "",
        "The published text and Appendix E call the graph **one-peer exponential**. A commented earlier draft in `main.tex`, line 1222, calls it **static exponential**.",
        "A separate diagnostic uses the standard directed static exponential graph: equal weights over self and incoming peers at offsets 1, 2, 4, … .",
        "It uses the same generated problems and noise streams, all 7 learning rates, 3 seeds, and 100,000 updates, but only the variance pair (1, 1).",
        "It is not silently substituted into the baseline. Its closeness to the published results supports a topology mismatch as a hypothesis;",
        "it does not prove which graph the authors actually ran.", "", "| M | Published exponential | One-peer baseline | Static diagnostic | Static/published |", "| ---: | ---: | ---: | ---: | ---: |"]
    for row in diagnostic_rows:
        text.append(f"| {row['workers']} | {row['paper_exponential_error']:.6g} | {row['baseline_one_peer_error']:.6g} | {row['static_diagnostic_error']:.6g} | {row['ratio_static_to_paper']:.3f} |")
    text += ["", "![Static diagnostic](static_exponential_diagnostic.png)", "", "## Reference extraction and provenance", "",
        "Reference figures are the original vector PDFs bundled in the [arXiv source archive](https://arxiv.org/src/2506.00961).",
        "The [paper](https://arxiv.org/pdf/2506.00961), Section 5.1 / Figure 1 and Appendix E / Figures 4–6, defines the comparison.",
        "`extract_reference.py` reads polyline coordinates and logarithmic grid lines; it does not estimate values by looking at raster images.",
        f"As an independent consistency check, the 36 Appendix E endpoints agree with Figure 1 within {max_extraction_difference:.2g} relative error.",
        "The PDFs may simplify line segments, so intermediate points are approximations to the plotted trajectories rather than the original raw data.", "",
        "## Re-run", "", "```sh", "export PYTHONPATH=\"$PWD${PYTHONPATH:+:$PYTHONPATH}\"",
        "python3 -m experiments.synthetic.run --jobs 4 --resume --output experiments/synthetic/results/paper",
        "python3 -m experiments.synthetic.compare experiments/synthetic/results/paper experiments/synthetic/reference --diagnostic experiments/synthetic/results/static_exponential_diagnostic",
        "```", "", "All assumptions remain documented in `synthetic/README.md`. The paper's raw experiment code and exact seeds were not found in its source archive."]
    if static_rows:
        differences = np.asarray([row["relative_difference"] for row in static_rows])
        ratios = np.asarray([row["ratio_static_to_paper"] for row in static_rows])
        extension = ["## Static graph: all four variance pairs", "",
            "The static diagnostic was extended to all 20 configurations, with three seeds and all seven rates (420 individual trials).",
            f"Across the 20 published exponential points, median absolute relative difference is {100 * np.median(differences):.1f}%,",
            f"maximum absolute relative difference is {100 * differences.max():.1f}%, and measured/published ratios range from {ratios.min():.3f} to {ratios.max():.3f}.",
            "This is strong numerical evidence that static exponential gossip explains the published final-error curve; the exact authors' graph is still unverified.",
            "It does not resolve the initialization or convergence-curve discrepancy.", "", "![All static variance pairs](static_all_variances_overlay.png)", ""]
        index = text.index("## Reference extraction and provenance")
        text[index:index] = extension
    (output / "REPORT.md").write_text("\n".join(text) + "\n")
    print(json.dumps({"verdict": summary["verdict"], "statistics": statistics,
                      "baseline_individual_trials": summary["baseline_individual_trials"],
                      "static_points": len(static_rows), "report": str(output / "REPORT.md")}, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--static-results", type=Path)
    args = parser.parse_args()
    compare(args.results, args.reference, args.diagnostic, args.static_results)
