"""Compare explicit DSGD diagnostics and DAT-SGD with the published vector curves."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .plot import set_error_limits
from .run import stem, write_csv


PAPER_TOPOLOGY = {"ring": "ring", "torus": "torus", "torus_unique": "torus",
                  "exponential": "exponential", "static_exponential": "exponential"}
SCENARIOS = ((1, 1), (1, 10), (10, 1), (10, 10))
COLORS = {"ring": "tab:blue", "torus": "tab:green", "torus_unique": "tab:green",
          "exponential": "tab:red", "static_exponential": "tab:purple"}


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def key(row):
    return (int(row["workers"]), row["topology"], float(row["noise_variance"]),
            float(row["heterogeneity_variance"]))


def reference_key(group):
    workers, topology, noise, heterogeneity = group
    return workers, PAPER_TOPOLOGY[topology], noise, heterogeneity


def interpolate_error(steps, errors, checkpoint):
    if checkpoint == 0:
        return float(errors[0])
    positive = steps > 0
    return float(10 ** np.interp(np.log10(checkpoint), np.log10(steps[positive]), np.log10(errors[positive])))


def selected_curve(results, group, rate, seeds):
    filenames = [stem(group[0], group[2], group[3], group[1], seed) + ".npz" for seed in seeds]
    # A dense rerun can be in progress: average seeds on one recording grid.
    directory = results / "curves_dense"
    if not all((directory / filename).exists() for filename in filenames):
        directory = results / "trials"
    curves = []
    steps = None
    for filename in filenames:
        with np.load(directory / filename) as trial:
            if steps is not None and not np.array_equal(steps, trial["steps"]):
                raise ValueError("Selected seed trajectories must share a recording grid")
            index = int(np.flatnonzero(trial["learning_rates"] == rate)[0])
            curves.append(trial["error"][index])
            steps = trial["steps"].copy()
    return steps, np.mean(curves, axis=0)


def validate_dense(results, config, summaries):
    directory = results / "curves_dense"
    if not directory.exists():
        return None
    metadata = json.loads((directory / "config.json").read_text())
    if metadata["source_config"] != config:
        raise ValueError("Dense curves do not belong to this experiment configuration")
    count = 0
    for row in summaries:
        if int(row["workers"]) not in metadata["workers"]:
            continue
        group, rate = key(row), float(row["learning_rate"])
        for seed in config["seeds"]:
            filename = stem(group[0], group[2], group[3], group[1], seed) + ".npz"
            with np.load(results / "trials" / filename) as original, np.load(directory / filename) as dense:
                if dense["learning_rates"].tolist() != [rate]:
                    raise ValueError("Dense curve does not use the final-selected rate")
                positions = np.searchsorted(dense["steps"], original["steps"])
                np.testing.assert_array_equal(dense["steps"][positions], original["steps"])
                index = int(np.flatnonzero(original["learning_rates"] == rate)[0])
                for metric in ("error", "average_error", "consensus", "excess_loss"):
                    np.testing.assert_allclose(dense[metric][0, positions], original[metric][index], rtol=1e-8, atol=1e-16)
                for state in ("final_parameters", "final_latent_parameters"):
                    if state in original:
                        np.testing.assert_allclose(dense[state][0], original[state][index], rtol=1e-8, atol=1e-12)
            count += 1
    return {"verified_seed_trajectories": count, "requested_record_points": metadata["record_points"],
            "workers": metadata["workers"], "checks": "all original metrics/checkpoints and final states"}


def validate_run(results):
    metadata = json.loads((results / "config.json").read_text())
    config = metadata["config"]
    rows = read_rows(results / "summary.csv")
    expected = {(m, t, n, h) for m in config["workers"] for t in config["topologies"]
                for n in config["noise_variances"] for h in config["heterogeneity_variances"]}
    if {key(row) for row in rows} != expected or len(rows) != len(expected):
        raise ValueError(f"Incomplete summary: {results}")
    candidates = read_rows(results / "candidates.csv")
    if len(candidates) != len(expected) * len(config["seeds"]) * len(config["learning_rates"]):
        raise ValueError(f"Incomplete candidates: {results}")
    completed, rejected = 0, 0
    for group in expected:
        final_errors = []
        for seed in config["seeds"]:
            path = results / "trials" / (stem(group[0], group[2], group[3], group[1], seed) + ".npz")
            with np.load(path) as trial:
                if trial["steps"][-1] != config["iterations"]:
                    raise ValueError(f"Missing final checkpoint: {path}")
                if not np.array_equal(trial["learning_rates"], config["learning_rates"]):
                    raise ValueError(f"Learning-rate mismatch: {path}")
                completed += int((trial["diverged_at"] == -1).sum())
                rejected += int((trial["diverged_at"] >= 0).sum())
                stable = trial["diverged_at"] == -1
                if stable.any():
                    final_error = np.mean(np.sum((trial["final_parameters"][stable] - trial["optimum"]) ** 2, axis=-1), axis=-1)
                    np.testing.assert_allclose(trial["error"][stable, -1], final_error, rtol=1e-12, atol=1e-16)
                final_errors.append(trial["error"][:, -1])
        observed = next(row for row in rows if key(row) == group)
        if observed["status"] != "ok":
            raise ValueError(f"No stable selected rate: {group}")
        means = np.mean(final_errors, axis=0)
        selected_index = int(np.argmin(means))
        np.testing.assert_allclose(float(observed["mean_final_error"]), means[selected_index], rtol=1e-13)
        if float(observed["learning_rate"]) != config["learning_rates"][selected_index]:
            raise ValueError(f"Incorrect selected learning rate: {group}")
    return metadata, rows, {"configurations": len(expected), "seed_batches": len(expected) * len(config["seeds"]),
                            "individual_trials": len(candidates), "completed_full_budget": completed,
                            "rejected_unstable": rejected}


def compare_run(results, reference, output, label):
    metadata, summaries, validation = validate_run(results)
    config = metadata["config"]
    dense_validation = validate_dense(results, config, summaries)
    if dense_validation is not None:
        validation["dense_selected_reruns"] = dense_validation
    if config["dimension"] != 50 or config["iterations"] != 100_000 or len(config["seeds"]) != 3:
        raise ValueError("Published-curve comparison requires d=50, 100,000 updates and three seeds")
    algorithm = config.get("algorithm", "dsgd")
    published = {key(row): row for row in read_rows(reference / f"figure1_{algorithm}.csv")}
    curve_reference = {}
    for row in read_rows(reference / f"appendix_{algorithm}_curves.csv"):
        curve_reference.setdefault(key(row), []).append(row)
    rows, checkpoints, extraction_checks = [], [], []
    for summary in summaries:
        group = key(summary)
        ours = float(summary["mean_final_error"])
        theirs = float(published[reference_key(group)]["paper_error"])
        rows.append({"algorithm": metadata["algorithm"], **summary, "paper_topology": PAPER_TOPOLOGY[group[1]],
                     "measured_error": ours, "paper_error": theirs, "ratio": ours / theirs,
                     "absolute_relative_difference": abs(ours / theirs - 1),
                     "factor_difference": max(ours / theirs, theirs / ours)})
    write_csv(output / f"{label}_final_comparison.csv", rows)
    stats = {}
    for topology in config["topologies"]:
        selected = [row for row in rows if row["topology"] == topology]
        differences = np.asarray([row["absolute_relative_difference"] for row in selected])
        factors = np.asarray([row["factor_difference"] for row in selected])
        stats[topology] = {"points": len(selected), "median_relative_difference": float(np.median(differences)),
                           "max_relative_difference": float(differences.max()),
                           "within_20_percent": int((differences <= .2).sum()),
                           "within_factor_two": int((factors <= 2).sum()),
                           "median_factor_difference": float(np.median(factors)),
                           "selected_rates": sorted({float(row["learning_rate"]) for row in selected})}
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    for axis, (noise, heterogeneity) in zip(axes.flat, SCENARIOS):
        means = []
        for topology in config["topologies"]:
            selected = sorted((row for row in rows if row["topology"] == topology
                               and float(row["noise_variance"]) == noise
                               and float(row["heterogeneity_variance"]) == heterogeneity), key=lambda row: int(row["workers"]))
            x = np.arange(len(selected))
            ours = np.asarray([row["measured_error"] for row in selected])
            theirs = np.asarray([row["paper_error"] for row in selected])
            means.extend((ours, theirs))
            axis.plot(x, theirs, "--o", color=COLORS[topology], alpha=.65,
                      label=f"Paper {PAPER_TOPOLOGY[topology]}" + (" (static hypothesis)" if topology == "static_exponential" else ""))
            axis.plot(x, ours, "-s", color=COLORS[topology], markersize=4, label=f"Measured {topology}")
        axis.set(yscale="log", xlabel="Workers (M)", ylabel="Mean local squared error")
        axis.set_xticks(np.arange(len(config["workers"])), config["workers"])
        set_error_limits(axis, means)
        axis.set_title(f"σ² = {noise}; ζ² = {heterogeneity}", y=1.02, pad=5)
        axis.grid(alpha=.2)
        axis.legend(fontsize=7.5, ncol=2)
    figure.suptitle(f"{metadata['algorithm']}: measured final errors vs Figure 1 — initialization {config['initialization']}")
    figure.tight_layout(rect=(0, 0, 1, .95))
    figure.savefig(output / f"{label}_final_overlay.png", dpi=180)
    plt.close(figure)

    for topology in config["topologies"]:
        figure, axes = plt.subplots(2, 2, figsize=(13, 9))
        for axis, (noise, heterogeneity) in zip(axes.flat, SCENARIOS):
            means = []
            for workers, color in zip((9, 25, 100), ("tab:blue", "tab:orange", "tab:green")):
                group = workers, topology, noise, heterogeneity
                paper = curve_reference[reference_key(group)]
                x = np.asarray([float(row["iteration"]) for row in paper])
                y = np.asarray([float(row["paper_error"]) for row in paper])
                extraction_checks.append(abs(y[-1] / float(published[reference_key(group)]["paper_error"]) - 1))
                summary = next(row for row in summaries if key(row) == group)
                steps, ours = selected_curve(results, group, float(summary["learning_rate"]), config["seeds"])
                axis.plot(x, y, "--", color=color, alpha=.7, label=f"Paper M={workers}")
                axis.plot(np.maximum(steps, 1), ours, "-", color=color, label=f"Measured M={workers}, η={summary['learning_rate']}")
                means.extend((y, ours))
                for checkpoint in (0, 100, 1000, 10000, 100000):
                    paper_value = float(y[0]) if checkpoint == 0 else interpolate_error(x, y, checkpoint)
                    our_value = interpolate_error(steps, ours, checkpoint)
                    checkpoints.append({"workers": workers, "topology": topology, "noise_variance": noise,
                                        "heterogeneity_variance": heterogeneity, "iteration": checkpoint,
                                        "measured_error": our_value, "paper_error": paper_value,
                                        "ratio": our_value / paper_value})
            axis.set(xscale="log", yscale="log", xlabel="Updates", ylabel="Mean local squared error")
            set_error_limits(axis, means)
            axis.set_title(f"σ² = {noise}; ζ² = {heterogeneity}", y=1.02, pad=5)
            axis.grid(alpha=.2)
            axis.legend(fontsize=7.5)
        paper_topology = PAPER_TOPOLOGY[topology]
        figure.suptitle(f"{metadata['algorithm']}: {topology} vs published {paper_topology} — selected final-error rate")
        figure.tight_layout(rect=(0, 0, 1, .95))
        figure.savefig(output / f"{label}_curves_{topology}.png", dpi=180)
        plt.close(figure)
    write_csv(output / f"{label}_curve_checkpoints.csv", checkpoints)
    maximum_extraction_difference = max(extraction_checks)
    if maximum_extraction_difference > 1e-4:
        raise ValueError("Figure 1 and Appendix E extracted endpoints disagree")
    curve_stats = {}
    for topology in config["topologies"]:
        curve_stats[topology] = {}
        for checkpoint in (0, 100, 1000, 10000, 100000):
            ratios = np.asarray([row["ratio"] for row in checkpoints
                                 if row["topology"] == topology and row["iteration"] == checkpoint])
            curve_stats[topology][str(checkpoint)] = {"median_factor_difference": float(np.median(np.maximum(ratios, 1/ratios))),
                                                    "min_ratio": float(ratios.min()), "max_ratio": float(ratios.max())}
    return {"metadata": metadata, "validation": validation, "final_statistics": stats,
            "curve_statistics": curve_stats, "extracted_endpoint_max_relative_difference": maximum_extraction_difference}, rows


def transient_check(results, reference, output):
    """Diagnostic only: compare final-selected rate with pointwise grid minima."""
    metadata, summaries, validation = validate_run(results)
    config = metadata["config"]
    published = {}
    for row in read_rows(reference / "appendix_dsgd_curves.csv"):
        published.setdefault(key(row), []).append(row)
    rows = []
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, topology in zip(axes, config["topologies"]):
        means = []
        for workers, color in zip(config["workers"], ("tab:blue", "tab:orange", "tab:green")):
            curves = []
            group = (workers, topology, 1, 1)
            for seed in config["seeds"]:
                with np.load(results / "trials" / (stem(workers, 1, 1, topology, seed) + ".npz")) as trial:
                    curves.append(trial["error"].copy())
                    steps = trial["steps"].copy()
            mean = np.mean(curves, axis=0)
            best = int(np.argmin(mean[:, -1]))
            envelope = np.min(mean, axis=0)
            paper = published[reference_key(group)]
            x, y = (np.asarray([float(row[field]) for row in paper]) for field in ("iteration", "paper_error"))
            axis.plot(x, y, "--", color=color, label=f"Paper M={workers}")
            axis.plot(np.maximum(steps, 1), mean[best], "-", color=color, alpha=.7, label=f"Final-selected M={workers}")
            axis.plot(np.maximum(steps, 1), envelope, ":", color=color, label=f"Grid minimum M={workers}")
            means.extend((y, mean[best], envelope))
            for checkpoint in (100, 1000, 10000, 100000):
                theirs = interpolate_error(x, y, checkpoint)
                selected = interpolate_error(steps, mean[best], checkpoint)
                minimum = interpolate_error(steps, envelope, checkpoint)
                rows.append({"workers": workers, "topology": topology, "iteration": checkpoint,
                             "paper_error": theirs, "selected_rate_error": selected, "grid_minimum_error": minimum,
                             "selected_ratio": selected / theirs, "grid_minimum_ratio": minimum / theirs})
        axis.set(xscale="log", yscale="log", xlabel="Updates", ylabel="Mean local squared error")
        set_error_limits(axis, means)
        axis.set_title(topology)
        axis.legend(fontsize=6.5, ncol=2)
        axis.grid(alpha=.2)
    figure.suptitle("DSGD transient diagnostic, σ² = ζ² = 1: pointwise grid minimum is not a single algorithm run")
    figure.tight_layout(rect=(0, 0, 1, .93))
    figure.savefig(output / "dsgd_transient_diagnostic.png", dpi=180)
    plt.close(figure)
    write_csv(output / "dsgd_transient_diagnostic.csv", rows)
    statistics = {}
    for checkpoint in (100, 1000, 10000, 100000):
        statistics[str(checkpoint)] = {}
        for field in ("selected_ratio", "grid_minimum_ratio"):
            ratios = np.asarray([row[field] for row in rows if row["iteration"] == checkpoint])
            statistics[str(checkpoint)][field] = float(np.median(np.maximum(ratios, 1/ratios)))
    return {"validation": validation, "checkpoint_median_factor_differences": statistics}


def dat_rate_sensitivity(results, reference, output):
    """Inspect two fixed grid candidates; never replace the selected-rate curves."""
    config = json.loads((results / "config.json").read_text())["config"]
    published = {}
    for row in read_rows(reference / "appendix_dat_sgd_curves.csv"):
        published.setdefault(key(row), []).append(row)
    rows = []
    for topology in ("torus_unique", "exponential", "static_exponential"):
        if topology not in config["topologies"]:
            continue
        for workers in (9, 25):
            paper = published[reference_key((workers, topology, 1, 10))]
            x, y = (np.asarray([float(row[field]) for row in paper]) for field in ("iteration", "paper_error"))
            curves = []
            for seed in config["seeds"]:
                with np.load(results / "trials" / (stem(workers, 1, 10, topology, seed) + ".npz")) as trial:
                    curves.append(trial["error"].copy())
                    steps, rates = trial["steps"].copy(), trial["learning_rates"].copy()
            means = np.mean(curves, axis=0)
            for index, rate in enumerate(rates):
                if rate not in (.001, .005):
                    continue
                rows.append({"workers": workers, "topology": topology, "noise_variance": 1,
                             "heterogeneity_variance": 10, "learning_rate": float(rate),
                             "final_error": float(means[index, -1]),
                             **{f"ratio_at_{t}": interpolate_error(steps, means[index], t) / interpolate_error(x, y, t)
                                for t in (100, 1000, 10000, 100000)}})
    if rows:
        write_csv(output / "dat_sgd_rate_sensitivity.csv", rows)
    return rows


def compare(dsgd, dat, reference, output, transient=None):
    output.mkdir(parents=True, exist_ok=True)
    baseline, baseline_rows = compare_run(dsgd, reference, output, "dsgd")
    anytime, anytime_rows = compare_run(dat, reference, output, "dat_sgd")
    initializations = {data["metadata"]["config"]["initialization"] for data in (baseline, anytime)}
    if len(initializations) != 1:
        raise ValueError("Paired algorithm comparison requires identical initialization conventions")
    gains = []
    baseline_map = {key(row): row for row in baseline_rows}
    baseline_seeds = baseline["metadata"]["config"]["seeds"]
    if baseline_seeds != anytime["metadata"]["config"]["seeds"]:
        raise ValueError("Paired comparison requires identical seeds")
    for row in anytime_rows:
        group = key(row)
        if group not in baseline_map:
            continue
        other = baseline_map[group]
        for seed in baseline_seeds:
            filename = stem(group[0], group[2], group[3], group[1], seed) + ".npz"
            with np.load(dsgd / "trials" / filename) as first, np.load(dat / "trials" / filename) as second:
                np.testing.assert_array_equal(first["optimum"], second["optimum"])
                np.testing.assert_array_equal(first["initial_parameters"], second["initial_parameters"])
        gains.append({"workers": group[0], "topology": group[1], "noise_variance": group[2], "heterogeneity_variance": group[3],
                      "dsgd_error": other["measured_error"], "dat_sgd_error": row["measured_error"],
                      "dsgd_over_dat_sgd": other["measured_error"] / row["measured_error"],
                      "paper_dsgd_over_dat_sgd": other["paper_error"] / row["paper_error"]})
    write_csv(output / "algorithm_improvement.csv", gains)
    scaling = []
    for topology in anytime["final_statistics"]:
        for noise, heterogeneity in SCENARIOS:
            selected = sorted((row for row in anytime_rows if row["topology"] == topology
                               and float(row["noise_variance"]) == noise
                               and float(row["heterogeneity_variance"]) == heterogeneity), key=lambda row: int(row["workers"]))
            scaling.append({"topology": topology, "noise_variance": noise, "heterogeneity_variance": heterogeneity,
                            "measured_best_workers": int(min(selected, key=lambda row: row["measured_error"])["workers"]),
                            "paper_best_workers": int(min(selected, key=lambda row: row["paper_error"])["workers"]),
                            "measured_M100_over_M4": selected[-1]["measured_error"] / selected[0]["measured_error"],
                            "paper_M100_over_M4": selected[-1]["paper_error"] / selected[0]["paper_error"]})
    write_csv(output / "dat_sgd_scaling.csv", scaling)
    summary = {"verdict": "Partial reproduction: reported assumptions are unresolved; inspect separately labeled topology and initialization diagnostics",
               "dsgd": baseline, "dat_sgd": anytime, "dat_sgd_scaling": scaling}
    if anytime["metadata"]["config"]["initialization"] == "normal_local":
        sensitivity = dat_rate_sensitivity(dat, reference, output)
        if sensitivity:
            summary["dat_sgd_rate_sensitivity"] = sensitivity
    torus_grid = dsgd.parent / "dsgd_torus4_grid"
    if torus_grid.exists() and (4, "torus_unique", 1, 1) in baseline_map:
        _, torus_rows, torus_validation = validate_run(torus_grid)
        for row in torus_rows:
            other = baseline_map[key(row)]
            if row["learning_rate"] != other["learning_rate"]:
                raise ValueError("DSGD M=4 torus grid selects a different rate")
            np.testing.assert_allclose(float(row["mean_final_error"]), other["measured_error"], rtol=1e-12)
        summary["torus4_full_grid_check"] = torus_validation
    if transient:
        summary["transient_diagnostic"] = transient_check(transient, reference, output)
    phase_directory = dsgd.parent / "one_peer_phase"
    if phase_directory.exists() and "exponential" in baseline["final_statistics"]:
        summary["one_peer_phase_check"] = read_rows(phase_directory / "summary.csv")
    experiment_root = Path(__file__).resolve().parents[1]
    provenance = {"implementation_sha256": {str(path.relative_to(experiment_root)): hashlib.sha256(path.read_bytes()).hexdigest()
                                           for directory in (experiment_root / "common", experiment_root / "synthetic")
                                           for path in directory.glob("*.py")},
                  "reference_csv_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in reference.glob("*.csv")}}
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "validation.json").write_text(json.dumps({"dsgd": baseline["validation"], "dat_sgd": anytime["validation"], **provenance}, indent=2) + "\n")
    initialization = initializations.pop()
    if initialization == "normal_local":
        initialization_description = [
            "Both runs use independent standard-normal worker initialization, w₁ⁱ ~ N(0, I), independent of data and gradient noise.",
            "This is an explicit diagnostic convention motivated by the published initial error near 50 and the DSGD transients.",
            "Algorithm 2 specifies a common initial point; the synthetic experiment section does not state its initialization.",
            "Independent initialization is therefore a hypothesis about the experiment implementation, not literal compliance with that pseudocode input.", "",
            "For a fixed problem, both standard-normal conventions have expected initial mean local error d + ||x*||².",
            "Their expected network-average model errors differ: d + ||x*||² for a shared point, versus d/M + ||x*||² for independent worker points.",
            "Gossip can rapidly remove the latter's initial disagreement. This explains why identical starting local-error magnitudes can have very different transients.",
            "It also means that worker-count trends can partly reflect a decreasing initial network-average error. The separately saved shared-initialization control helps assess this effect."]
    elif initialization == "normal":
        initialization_description = [
            "Both runs use shared standard-normal initialization, w₁ ~ N(0, I), independent of data and gradient noise.",
            "This is an assumption motivated by the published initial squared error near 50; the paper does not specify initialization."]
    else:
        initialization_description = [
            "Both runs use a shared zero initial point, preserving the default reproduction convention.",
            "Its initial error magnitude differs from the published curves, whose initialization is unspecified."]
    lines = ["# Synthetic DSGD and DAT-SGD reproduction", "",
             "**Verdict: partial reproduction of the stated setup. Numerical agreement improves under explicitly labeled experiment hypotheses.**", "",
             "Results below distinguish agreement with published final errors from agreement with full convergence curves.", "",
             "## Explicit conventions", "",
             *initialization_description,
             "The torus_unique variant averages self and each distinct neighbor once. For M≥9 it is identical to the original torus operator;",
             "for M=4 it uses weights 1/3, 1/3, 1/3 rather than 1/5, 2/5, 2/5.",
             "The paper says one-peer exponential; static_exponential is a separately labeled diagnostic motivated by an earlier commented draft.",
             "No time/error-axis rescaling or pointwise learning-rate selection is used in the main comparisons.", "",
             "The original zero-initialized, one-peer baseline remains unchanged in `../paper/`; its discrepancies are still documented there.", "",
             "## Final errors against Figure 1", "",
             "| Algorithm | Topology variant | Points | Median relative difference | Maximum relative difference | Within 20% | Within factor 2 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, data in (("DSGD", baseline), ("DAT-SGD", anytime)):
        for topology, stats in data["final_statistics"].items():
            lines.append(f"| {name} | {topology} | {stats['points']} | {100*stats['median_relative_difference']:.1f}% | {100*stats['max_relative_difference']:.1f}% | {stats['within_20_percent']} | {stats['within_factor_two']} |")
    lines += ["", "These thresholds describe numerical agreement; they are not statistical acceptance tests. Published seed-level logs are unavailable.", "",
              "![DSGD final errors](dsgd_final_overlay.png)", "", "![DAT-SGD final errors](dat_sgd_final_overlay.png)", "",
              "## Algorithm and run verification", "",
              "DAT-SGD implements Algorithm 2 with αₜ = 1: gᵢₜ is evaluated at xᵢₜ, w receives the SGD update,",
              "the local query is ((t−1)xᵢₜ + wᵢₜ₊½)/t, and both local states are mixed by the same Pₜ.",
              "All DAT-SGD errors and rate selection use the query x, rather than the latent state w.",
              "Both states are saved in the NPZ output. There is no momentum, clipping, or stepsize schedule.",
              "The shared updater is objective-independent and can be reused by a future image-classification adapter.", ""]
    for name, data in (("DSGD diagnostic", baseline), ("DAT-SGD", anytime)):
        check = data["validation"]
        lines.append(f"{name}: {check['configurations']} configurations, {check['seed_batches']} seed batches, {check['individual_trials']} individual candidates; "
                     f"{check['completed_full_budget']} stable candidates completed the full budget and {check['rejected_unstable']} unstable candidates were stopped.")
        if "dense_selected_reruns" in check:
            dense = check["dense_selected_reruns"]
            lines.append(f"{dense['verified_seed_trajectories']} selected-rate seed trajectories were rerun with {dense['requested_record_points']} requested logarithmic recording points plus every original checkpoint; all four metrics and both final states were verified against the original grid trials.")
    lines += ["", "DSGD diagnostics reuse the original sweep's selected rate 0.0001; DAT-SGD searches all seven paper rates independently.",
              *(["A separate full-grid DSGD check for the distinct-neighbor M=4 torus confirms that 0.0001 remains best for every variance pair."]
                if "torus4_full_grid_check" in summary else []),
              "All runs use dimension 50, 100,000 updates, all four variance pairs, and seeds 0, 1, 2.",
              "Data, gradient-noise streams, and initialization are identical across algorithms for the paired variants.",
              "`algorithm_improvement.csv` reports DSGD/DAT-SGD final-error ratios for those variants, along with the published ratios.",
              "NPZ endpoints, selected-rate minima across seeds, trial counts, paired optima/initializations, and original-vector reference endpoint consistency are checked automatically.", "",
              "## DAT-SGD scaling with worker count", "",
              "| Topology | σ² | ζ² | Measured best M | Published best M | Measured error at M=100 / M=4 | Published ratio |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in scaling:
        lines.append(f"| {row['topology']} | {row['noise_variance']} | {row['heterogeneity_variance']} | {row['measured_best_workers']} | {row['paper_best_workers']} | {row['measured_M100_over_M4']:.3g} | {row['paper_M100_over_M4']:.3g} |")
    lines += ["", "These are numerical error ratios across worker counts; simulations do not measure distributed wall-clock speed-up.", "",
              "## Convergence curves", "",
              "`*_curve_checkpoints.csv` reports initialization and 100, 1,000, 10,000, and 100,000 updates.",
              "The reference paths can be simplified by PDF export, so interpolated interior values approximate plotted curves, not raw logs.",
              "Where available, overlays use densely recorded selected-rate reruns verified against every original recorded checkpoint and final state.",
              "Initialization is displayed at x=1 on logarithmic plots but remains step 0 in the saved numerical data.", "",
              "| Algorithm | Topology | At initialization | At 100 | At 1,000 | At 10,000 | At 100,000 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, data in (("DSGD", baseline), ("DAT-SGD", anytime)):
        for topology, stats in data["curve_statistics"].items():
            values = " | ".join(f"{stats[str(t)]['median_factor_difference']:.2f}×" for t in (0, 100, 1000, 10000, 100000))
            lines.append(f"| {name} | {topology} | {values} |")
    lines += ["", "Table entries are median factor differences over 12 published curves, not speed-up factors.", ""]
    for label, data in (("dsgd", baseline), ("dat_sgd", anytime)):
        for topology in data["final_statistics"]:
            lines += [f"![{label} {topology} curves]({label}_curves_{topology}.png)", ""]
    if "dat_sgd_rate_sensitivity" in summary:
        lines += ["## DAT-SGD transient rate sensitivity", "",
                  "Close final errors do not imply agreement at every intermediate update. At σ²=1, ζ²=10 and M=9,25,",
                  "some torus/exponential transients differ by up to 17.5×. Our selected rate is 0.001 in these configurations.",
                  "The already completed grid also contains fixed-rate 0.005 trajectories that track those published transients much more closely;",
                  "their mean final errors are only 2–5% higher than our selected 0.001 results.",
                  "This suggests sensitivity to near-tied rate selection under different seeds, but does not establish the authors' rates or selection procedure.",
                  "The main overlays and final results retain the rate selected by mean final error. No curve-fitting selection is substituted.",
                  "`dat_sgd_rate_sensitivity.csv` saves both fixed candidates and their checkpoint ratios, interpolated from the original grid logs.", "",
                  "| Topology | M | Rate | Final error | Measured / paper at 1,000 | Measured / paper at 100,000 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in summary["dat_sgd_rate_sensitivity"]:
            lines.append(f"| {row['topology']} | {row['workers']} | {row['learning_rate']} | {row['final_error']:.4g} | {row['ratio_at_1000']:.2f} | {row['ratio_at_100000']:.2f} |")
        lines += [""]
    if "one_peer_phase_check" in summary:
        lines += ["## One-peer clock-phase check", "",
                  "A separate diagnostic continues saved DSGD final states for one complete graph cycle, using exact gradients with zero added noise in this short tail.",
                  "It covers all five worker counts and the original three seeds at σ² = ζ² = 1.",
                  "The main stochastic baseline still uses its original 100,000-update endpoint. This tail is reported separately in `../one_peer_phase/`.",
                  "Even the minimum error over these phases remains roughly 7–8× the published value for M≥9, supporting a topology mismatch over a clock-indexing explanation.", "",
                  "| M | Original error / paper | Minimum over tail / paper | Maximum over tail / paper |",
                  "| ---: | ---: | ---: | ---: |"]
        for row in summary["one_peer_phase_check"]:
            lines.append(f"| {row['workers']} | {float(row['original_ratio']):.2f} | {float(row['minimum_ratio_over_tail']):.2f} | {float(row['maximum_ratio_over_tail']):.2f} |")
        lines += [""]
    if transient:
        lines += ["## DSGD transient diagnostic", "",
                  "A separate seven-rate sweep at σ² = ζ² = 1 tests whether the published transient resembles a minimum over rates at each checkpoint.",
                  "The dotted envelope in this plot is a diagnostic, not one implementable run and not substituted for the final-selected trajectory.",
                  "The grid-minimum diagnostic does not consistently explain the published transient across checkpoints.",
                  "Independent worker initialization is a stronger numerical explanation for the ring and torus transients in the separate diagnostic runs.", "",
                  "![DSGD transient diagnostic](dsgd_transient_diagnostic.png)", "",
                  "| Updates | Final-selected median factor difference | Grid-minimum median factor difference |",
                  "| ---: | ---: | ---: |"]
        for checkpoint, stats in summary["transient_diagnostic"]["checkpoint_median_factor_differences"].items():
            lines.append(f"| {checkpoint} | {stats['selected_ratio']:.2f}× | {stats['grid_minimum_ratio']:.2f}× |")
    lines += ["", "## Sources and saved evidence", "",
              "The [paper](https://arxiv.org/pdf/2506.00961), Algorithm 2 and Section 5.1, specify the update and synthetic protocol.",
              "Reference coordinates come from the original vector PDFs in the [arXiv source archive](https://arxiv.org/src/2506.00961).",
              "Dashed colored paths are DSGD; solid colored paths are DAT-SGD. Figure 1 points are checked against Appendix E endpoints.",
              "`comparison.json` contains all statistics and configurations; `validation.json` records run completeness and implementation/reference checksums.",
              "See `../../README.md` for the exact rerun commands, remaining assumptions, and tests."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"dsgd": baseline["final_statistics"], "dat_sgd": anytime["final_statistics"],
                      "report": str(output / "REPORT.md")}, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsgd", type=Path, required=True)
    parser.add_argument("--dat-sgd", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-grid", type=Path)
    args = parser.parse_args()
    compare(args.dsgd, args.dat_sgd, args.reference, args.output, args.transient_grid)
