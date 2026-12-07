"""Analyze independent seed replication and graph-limit diagnostics.

Twenty-seed aggregates are explicitly separate from the paper's three-seed
protocol. All three-seed subsets are reported without choosing favorable seeds.
"""

import argparse
from itertools import combinations
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .compare_algorithms import interpolate_error, key, read_rows, reference_key, validate_run
from .plot import set_error_limits
from .run import stem, write_csv


def seed_subsets(final_errors):
    """Select one final-error-minimizing rate per three-seed subset."""
    indices = np.asarray(list(combinations(range(len(final_errors)), 3)))
    means = final_errors[indices].mean(axis=1)
    selected = np.argmin(means, axis=1)
    return indices, selected, means[np.arange(len(means)), selected]


def load_group(sources, group):
    trials, ids, steps, rates = [], [], None, None
    for source in sources:
        config = json.loads((source / "config.json").read_text())["config"]
        for seed in config["seeds"]:
            with np.load(source / "trials" / (stem(group[0], group[2], group[3], group[1], seed) + ".npz")) as trial:
                if steps is not None:
                    np.testing.assert_array_equal(steps, trial["steps"])
                    np.testing.assert_array_equal(rates, trial["learning_rates"])
                steps, rates = trial["steps"].copy(), trial["learning_rates"].copy()
                trials.append(trial["error"].copy())
                ids.append(seed)
    if len(ids) != len(set(ids)) or set(ids) != set(range(20)):
        raise ValueError("Replication analysis requires exactly the independent seeds 0..19")
    order = np.argsort(ids)
    return steps, rates, np.stack(trials)[order]


def verify_dense_grid(original, dense):
    count = 0
    for path in (dense / "trials").glob("*.npz"):
        with np.load(path) as current, np.load(original / "trials" / path.name) as previous:
            for field in ("initial_parameters", "optimum", "learning_rates"):
                np.testing.assert_array_equal(current[field], previous[field])
            shared, positions, old_positions = np.intersect1d(current["steps"], previous["steps"], return_indices=True)
            if shared[-1] != 100000:
                raise ValueError("Dense verification requires the final checkpoint")
            for field in ("error", "average_error", "consensus", "excess_loss"):
                np.testing.assert_allclose(current[field][:, positions], previous[field][:, old_positions], rtol=1e-12, atol=1e-16)
            for field in ("final_parameters", "final_latent_parameters"):
                np.testing.assert_allclose(current[field], previous[field], rtol=1e-12, atol=1e-13)
        count += 1
    if count != 18:
        raise ValueError("Expected all 18 dense original seed/grid reruns")
    return count


def summarize_group(group, rates, curves, paper_error, algorithm):
    final = curves[:, :, -1]
    means = final.mean(axis=0)
    best = int(np.argmin(means))
    original_best = int(np.argmin(final[:3].mean(axis=0)))
    indices, selected, subset_errors = seed_subsets(final)
    lower, median, upper = np.quantile(subset_errors, [.025, .5, .975])
    row = {"algorithm": algorithm, "workers": group[0], "topology": group[1],
           "noise_variance": group[2], "heterogeneity_variance": group[3],
           "num_seeds": len(curves), "original_selected_rate": float(rates[original_best]),
           "replicated_selected_rate": float(rates[best]),
           "original_error": float(final[:3, original_best].mean()), "replicated_error": float(means[best]),
           "paper_error": paper_error, "replicated_ratio": float(means[best] / paper_error),
           "three_seed_subset_q025": float(lower), "three_seed_subset_median": float(median),
           "three_seed_subset_q975": float(upper), "paper_inside_central_95_percent": bool(lower <= paper_error <= upper)}
    frequencies = {str(float(rate)): int((selected == i).sum()) / len(indices) for i, rate in enumerate(rates)}
    subsets = [{"algorithm": algorithm, "workers": group[0], "topology": group[1],
                "noise_variance": group[2], "heterogeneity_variance": group[3],
                "seeds": ",".join(map(str, triple)), "learning_rate": float(rates[index]),
                "mean_final_error": float(error), "ratio_to_paper": float(error / paper_error)}
               for triple, index, error in zip(indices, selected, subset_errors)]
    return row, frequencies, subsets, best, original_best, indices, selected


def investigate(root, reference, output):
    output.mkdir(parents=True, exist_ok=True)
    names = ("dat_sgd_local_initialization", "dat_sgd_rate_original_dense", "dat_sgd_rate_replicates",
             "dat_sgd_four_worker_replicates", "dsgd_four_worker_original_grid", "dsgd_four_worker_replicates")
    validations, configs = {}, {}
    for name in names:
        metadata, _, validation = validate_run(root / name)
        config = metadata["config"]
        if config["dimension"] != 50 or config["iterations"] != 100000 or config["initialization"] != "normal_local":
            raise ValueError("Diagnostics require the same d=50, T=100000, independent-normal convention")
        if config["learning_rates"] != [.0001, .0005, .001, .005, .01, .05, .1]:
            raise ValueError("Every seed replication must retain the full paper rate grid")
        validations[name], configs[name] = validation, metadata
    verified_dense = verify_dense_grid(root / "dat_sgd_local_initialization", root / "dat_sgd_rate_original_dense")
    published = {algorithm: {key(row): float(row["paper_error"]) for row in read_rows(reference / f"figure1_{algorithm}.csv")}
                 for algorithm in ("dsgd", "dat_sgd")}
    reference_curves = {}
    for row in read_rows(reference / "appendix_dat_sgd_curves.csv"):
        reference_curves.setdefault(key(row), []).append(row)
    summaries, frequencies, subsets, checkpoints = [], [], [], []
    figure, axes = plt.subplots(2, 3, figsize=(16, 9))
    for column, topology in enumerate(("torus_unique", "exponential", "static_exponential")):
        for row_index, workers in enumerate((9, 25)):
            group = workers, topology, 1, 10
            steps, rates, curves = load_group([root / "dat_sgd_rate_original_dense", root / "dat_sgd_rate_replicates"], group)
            paper_error = published["dat_sgd"][reference_key(group)]
            summary, freq, draws, best, original_best, indices, selected = summarize_group(group, rates, curves, paper_error, "DAT-SGD")
            summaries.append(summary); subsets.extend(draws)
            frequencies.append({"workers": workers, "topology": topology, "selection_frequencies": freq})
            mean, original_mean = curves[:, best].mean(axis=0), curves[:3, original_best].mean(axis=0)
            paper = reference_curves[reference_key(group)]
            x, y = (np.asarray([float(point[field]) for point in paper]) for field in ("iteration", "paper_error"))
            subset_curves = curves[indices, selected[:, None]].mean(axis=1)
            low, high = np.quantile(subset_curves, [.025, .975], axis=0)
            axis = axes[row_index, column]
            axis.fill_between(np.maximum(steps, 1), low, high, color="tab:blue", alpha=.14, label="Central 95% of 3-seed subsets")
            axis.plot(x, y, "--", color="black", label="Published 3-seed curve")
            axis.plot(np.maximum(steps, 1), original_mean, color="tab:orange", label=f"Original seeds 0–2, η={rates[original_best]:g}")
            axis.plot(np.maximum(steps, 1), mean, color="tab:blue", label=f"All 20 seeds, η={rates[best]:g}")
            axis.set(xscale="log", yscale="log", xlabel="Updates", ylabel="Mean local squared error")
            set_error_limits(axis, [y, mean, original_mean, low, high])
            axis.set_title(f"{topology}; M={workers}", y=1.02)
            axis.grid(alpha=.2); axis.legend(fontsize=7)
            for step in (100, 1000, 10000, 100000):
                theirs = interpolate_error(x, y, step)
                checkpoints.append({"workers": workers, "topology": topology, "iteration": step,
                                    "paper_error": theirs, "original_ratio": interpolate_error(steps, original_mean, step) / theirs,
                                    "replicated_ratio": interpolate_error(steps, mean, step) / theirs})
    figure.suptitle("DAT-SGD rate-selection replication: σ²=1, ζ²=10 — full grid, fixed rates per seed subset")
    figure.tight_layout(rect=(0, 0, 1, .95))
    figure.savefig(output / "dat_sgd_replicated_curves.png", dpi=180); plt.close(figure)
    four_worker = []
    scenarios = ((1, 1), (1, 10), (10, 1), (10, 10))
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, algorithm, sources in zip(axes, ("dsgd", "dat_sgd"),
            ((root / "dsgd_four_worker_original_grid", root / "dsgd_four_worker_replicates"),
             (root / "dat_sgd_local_initialization", root / "dat_sgd_four_worker_replicates"))):
        selected_rows = []
        for noise, heterogeneity in scenarios:
            group = 4, "ring", noise, heterogeneity
            _, rates, curves = load_group(sources, group)
            summary, freq, draws, *_ = summarize_group(group, rates, curves, published[algorithm][group], algorithm.upper().replace("_", "-"))
            four_worker.append(summary); subsets.extend(draws); selected_rows.append(summary)
        x = np.arange(4)
        original, expanded, paper = (np.asarray([row[field] for row in selected_rows]) for field in ("original_error", "replicated_error", "paper_error"))
        low, high = (np.asarray([row[field] for row in selected_rows]) for field in ("three_seed_subset_q025", "three_seed_subset_q975"))
        axis.fill_between(x, low, high, color="tab:blue", alpha=.15, label="Central 95% of 3-seed subsets")
        axis.plot(x, paper, "--D", color="black", label="Paper")
        axis.plot(x, original, "-o", color="tab:orange", label="Original seeds 0–2")
        axis.plot(x, expanded, "-s", color="tab:blue", label="All 20 seeds")
        axis.set(yscale="log", xlabel="(σ², ζ²)", ylabel="Mean local squared error")
        axis.set_xticks(x, [str(pair) for pair in scenarios])
        set_error_limits(axis, [original, expanded, paper, low, high])
        axis.set_title(algorithm.upper().replace("_", "-") + "; M=4 ring", y=1.02)
        axis.grid(alpha=.2); axis.legend(fontsize=8)
    figure.tight_layout(); figure.savefig(output / "four_worker_replication.png", dpi=180); plt.close(figure)
    write_csv(output / "dat_sgd_replication.csv", summaries)
    write_csv(output / "dat_sgd_curve_checkpoints.csv", checkpoints)
    write_csv(output / "four_worker_replication.csv", four_worker)
    write_csv(output / "three_seed_subsets.csv", subsets)
    graph_rows = read_rows(root / "stationary_graphs/summary.csv")
    graph_seeds = read_rows(root / "stationary_graphs/seed_biases.csv")
    maximum_original_gap = max(max(row["original_ratio"], 1/row["original_ratio"]) for row in checkpoints if row["iteration"] < 100000)
    maximum_replicated_gap = max(max(row["replicated_ratio"], 1/row["replicated_ratio"]) for row in checkpoints if row["iteration"] < 100000)
    additional = {field: sum(validation[field] for name, validation in validations.items() if name != "dat_sgd_local_initialization")
                  for field in ("individual_trials", "completed_full_budget", "rejected_unstable")}
    summary = {"note": "Independent replication and hypotheses; original 3-seed results and defaults remain unchanged.",
               "configs": configs, "validations": validations, "verified_original_dense_seed_batches": verified_dense,
               "additional_trial_totals": additional,
               "dat_sgd_replication": summaries, "rate_selection_frequencies": frequencies,
               "original_max_intermediate_factor": maximum_original_gap, "replicated_max_intermediate_factor": maximum_replicated_gap,
               "four_worker_replication": four_worker, "stationary_graphs": graph_rows,
               "stationary_max_cycle_residual": max(float(row["cycle_residual"]) for row in graph_seeds),
               "implementation_sha256": {str(path.relative_to(Path(__file__).parents[1])): hashlib.sha256(path.read_bytes()).hexdigest()
                                          for folder in (Path(__file__).parent, Path(__file__).parents[1] / "common") for path in folder.glob("*.py")},
               "reference_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in reference.iterdir() if path.suffix in (".pdf", ".csv", ".json")}}
    conference_check = reference / "conference_reference_check.json"
    if conference_check.exists():
        summary["conference_reference_check"] = json.loads(conference_check.read_text())
    (output / "investigation.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Further synthetic reproduction investigation", "",
             "The additional runs explain the largest DAT-SGD transient gaps. The DSGD one-peer exponential mismatch persists in the noiseless periodic limit.", "",
             "## DAT-SGD learning-rate replication", "",
             "17 additional independent seeds (3–19) were run for σ²=1, ζ²=10, M=9,25, on torus, one-peer exponential, and static exponential.",
             "All seven paper learning rates completed 100,000 updates. Original seeds 0–2 were rerun with dense full-grid logging and verified against the existing trials.",
             "The combined 20-seed mean selects a single final-error-minimizing rate per configuration. This larger sample is a diagnostic, not the paper's three-seed protocol.",
             "Every one of the 1,140 possible three-seed subsets is also evaluated, selecting one rate by final mean error per subset. No favorable seed subset is chosen for presentation.",
             "The shaded ranges are pointwise ranges over correlated subsets of the observed 20 seeds; they are not formal confidence intervals for the authors' results.", "",
             "| Graph variant | M | Original rate | 20-seed rate | 20-seed final error / paper | 3-seed subsets selecting 0.005 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row, freq in zip(summaries, frequencies):
        lines.append(f"| {row['topology']} | {row['workers']} | {row['original_selected_rate']} | {row['replicated_selected_rate']} | {row['replicated_ratio']:.3f} | {100*freq['selection_frequencies']['0.005']:.1f}% |")
    lines += ["", f"Across the investigated configurations at 100, 1,000, and 10,000 updates, the maximum factor difference falls from {maximum_original_gap:.2f}× to {maximum_replicated_gap:.2f}×.",
              "This supports seed-sensitive rate selection as an explanation of those transient gaps, without establishing the authors' exact seeds or chosen rates.", "",
              "![DAT-SGD replicated curves](dat_sgd_replicated_curves.png)", "",
              "## Four-worker replication", "",
              "Both algorithms were run with 17 additional independent seeds on the four-worker ring, for all four variance pairs and the full learning-rate grid.",
              "The following table compares the 20-seed selected endpoint and the central 95% range of all three-seed subset endpoints.", "",
              "| Algorithm | σ² | ζ² | 20-seed error / paper | Paper within central 95% subset range |",
              "| --- | ---: | ---: | ---: | --- |"]
    for row in four_worker:
        lines.append(f"| {row['algorithm']} | {row['noise_variance']} | {row['heterogeneity_variance']} | {row['replicated_ratio']:.3f} | {row['paper_inside_central_95_percent']} |")
    lines += ["", "Published points outside the empirical subset range remain unexplained; extra seeds do not establish a complete reproduction.", "",
              "![Four-worker replication](four_worker_replication.png)", "",
              "## DSGD graph discrimination", "",
              "For the original three data seeds at σ²=ζ²=1 and rate 0.0001, a matrix-free linear solve finds DSGD's noiseless periodic limit.",
              "It uses the same unnormalized least-squares objectives and local-error metric. Each periodic fixed-point residual is checked; a test compares the solver with an independent dense affine-system solution.",
              "The values below are limiting deterministic bias / published noisy final error. They do not replace the 100,000-update stochastic experiments.", "",
              "| Graph hypothesis | M=4 | M=9 | M=25 | M=49 | M=100 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for hypothesis in ("one_peer", "one_peer_floor", "one_peer_bidirectional", "static_directed", "static_symmetric", "cycle_gossip"):
        ratios = [float(next(row for row in graph_rows if row["hypothesis"] == hypothesis and int(row["workers"]) == m)["endpoint_bias_over_paper"]) for m in (4, 9, 25, 49, 100)]
        lines.append(f"| {hypothesis} | " + " | ".join(f"{ratio:.3f}" for ratio in ratios) + " |")
    lines += ["", "Definitions: one_peer is the original half-self/half-peer, ceil(log₂ M) schedule. one_peer_floor omits the largest offset for non-powers of two.",
              "one_peer_bidirectional mixes self and both ±offset peers equally, communicating with two peers. static_directed is the original self-plus-positive-powers-of-two diagnostic.",
              "static_symmetric averages self and all distinct ±powers-of-two neighbors. cycle_gossip performs a complete one-peer cycle after each gradient, using ceil(log₂ M) communication rounds per gradient.",
              "Cycle-averaging the one-peer limiting local states still leaves roughly 4.7–5.7× the paper's error for M≥9; it does not explain the discrepancy.",
              "The static directed graph remains the closest of these hypotheses overall. The one-peer discrepancy is dominated by deterministic disagreement, not noise or a short training budget.", "",
              "## What remains unresolved", "",
              "Independent worker initialization still explains the curves much better than the common point in Algorithm 2. The existing shared-point control is retained.",
              "The static exponential hypothesis has supporting numerical evidence and an earlier commented draft in the arXiv source, but the published experiment text names one-peer exponential.",
              "No author experiment code was found on the [arXiv page](https://arxiv.org/abs/2506.00961), [conference page](https://proceedings.mlr.press/v267/eisen25a.html), or the checked author pages.",
              "The official conference PDF was downloaded and inspected: its synthetic protocol repeats the arXiv settings and does not specify initialization, seeds, or the missing graph weights.",
              *(["All 24 Figure 1 data polylines have identical coordinates in the arXiv and official conference PDFs; a version change does not explain the four-worker reference points."] if "conference_reference_check" in summary else []),
              "OpenReview's public page/API could not be read in this environment (verification challenge / HTTP 403); it was not used as evidence of code availability.", "",
              "## Saved evidence", "",
              "`investigation.json` records complete configurations, budgets, statistics, and implementation hashes. CSVs contain seed-subset selections and curve checkpoints.",
              f"Additional runs contain {additional['individual_trials']} candidates: {additional['completed_full_budget']} completed all 100,000 updates; {additional['rejected_unstable']} unstable DSGD candidates were stopped and excluded from selection.",
              "`../stationary_graphs/` contains every per-seed periodic limit and graph hypothesis. All original runs and reports are preserved.",
              "See `../../README.md` for exact commands and the optional SciPy dependency."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"original_max_intermediate_factor": maximum_original_gap, "replicated_max_intermediate_factor": maximum_replicated_gap,
                      "rate_selection_frequencies": frequencies, "four_worker_replication": four_worker,
                      "report": str(output / "REPORT.md")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    investigate(args.results_root, args.reference, args.output)
