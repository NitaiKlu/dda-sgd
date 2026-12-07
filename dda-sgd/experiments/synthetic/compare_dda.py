"""Audit and compare fixed-momentum DDA-SGD with paired synthetic baselines."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .compare_algorithms import key, read_rows, validate_run
from .dda_run import trial_path
from .plot import set_error_limits
from .run import stem, write_csv


def audit_dda(output):
    metadata = json.loads((output / "config.json").read_text())
    config = metadata["config"]
    summaries = read_rows(output / "summary.csv")
    expected = {(m, name, n, h) for m in config["workers"] for name in config["topologies"]
                for n in config["noise_variances"] for h in config["heterogeneity_variances"]}
    if len(summaries) != len(expected) or {key(row) for row in summaries} != expected:
        raise ValueError("incomplete DDA summary")
    candidates = read_rows(output / "candidates.csv")
    if len(candidates) != len(expected) * len(config["seeds"]) * len(config["learning_rates"]) * len(config["block_lengths"]):
        raise ValueError("incomplete DDA candidate table")
    stable, divergent, checked = 0, 0, 0
    for row in summaries:
        m, name, n, h = key(row)
        means = []
        for b in config["block_lengths"]:
            errors = []
            for seed in config["seeds"]:
                with np.load(trial_path(output, m, n, h, name, seed, b)) as trial:
                    np.testing.assert_array_equal(trial["learning_rates"], config["learning_rates"])
                    if int(trial["steps"][-1]) != config["iterations"] or int(trial["block_length"]) != b:
                        raise ValueError("DDA checkpoint or B mismatch")
                    if int(trial["communication_rounds"]) != config["iterations"] or int(trial["gradient_samples_per_worker"]) != config["iterations"]:
                        raise ValueError("DDA budget mismatch")
                    if int(trial["used_gradient_samples_per_worker"]) != config["iterations"] - b:
                        raise ValueError("DDA terminal block not charged")
                    valid = trial["diverged_at"] == -1
                    stable += int(valid.sum())
                    divergent += int((~valid).sum())
                    error = np.mean(np.sum((trial["final_parameters"][valid] - trial["optimum"]) ** 2, axis=-1), axis=-1)
                    np.testing.assert_allclose(error, trial["error"][valid, -1], rtol=1e-12, atol=1e-16)
                    np.testing.assert_allclose(trial["error"][valid], trial["average_error"][valid] + trial["consensus"][valid], rtol=1e-12, atol=1e-14)
                    errors.append(trial["error"][:, -1])
                    checked += 1
            means.append(np.mean(errors, axis=0))
        best_b, best_rate = np.unravel_index(np.argmin(means), np.shape(means))
        if row["status"] != "ok" or int(row["block_length"]) != config["block_lengths"][best_b] or float(row["learning_rate"]) != config["learning_rates"][best_rate]:
            raise ValueError("incorrect DDA joint B/rate selection")
        np.testing.assert_allclose(float(row["mean_final_error"]), means[best_b][best_rate], rtol=1e-13)
    return config, summaries, {"completed_full_budget_candidates": stable, "divergent_candidates": divergent,
                               "seed_block_files_checked": checked, "joint_selection_verified": len(summaries)}


def selected_trial(output, group, row, seed, dda=False, macro=False):
    m, name, n, h = group
    filename = (trial_path(output / "curves_macro" if macro else output, m, n, h, name, seed, int(row["block_length"])) if dda
                else output / "trials" / (stem(m, n, h, name, seed) + ".npz"))
    with np.load(filename) as saved:
        trial = {name: saved[name].copy() for name in saved.files}
    index = int(np.flatnonzero(trial["learning_rates"] == float(row["learning_rate"]))[0])
    if trial["diverged_at"][index] != -1:
        raise ValueError("selected trial diverged")
    return trial, index


def compare(dda, dsgd, dat, output, validation=None):
    output.mkdir(parents=True, exist_ok=True)
    config, dda_rows, audit = audit_dda(dda)
    # Existing DAT runs contain extra topology diagnostics; restrict the paired
    # comparison to exactly the symmetric graphs in the DDA configuration.
    baseline_rows = {}
    baseline_audits = {}
    for name, path in (("DSGD", dsgd), ("DAT-SGD", dat)):
        metadata = json.loads((path / "config.json").read_text())
        other = metadata["config"]
        for field in ("dimension", "iterations", "initialization", "seeds", "workers",
                      "noise_variances", "heterogeneity_variances", "learning_rates"):
            if other[field] != config[field]:
                raise ValueError(f"unpaired {name} configuration: {field}")
        validate_run(path)
        baseline_rows[name] = {key(row): row for row in read_rows(path / "summary.csv")}
        baseline_audits[name] = "all saved final outputs and mean-based learning-rate selections verified"
    paired = []
    for row in dda_rows:
        group = key(row)
        baseline = {name: rows[group] for name, rows in baseline_rows.items()}
        for seed in config["seeds"]:
            source, _ = selected_trial(dda, group, row, seed, dda=True)
            for name, path in (("DSGD", dsgd), ("DAT-SGD", dat)):
                other, _ = selected_trial(path, group, baseline[name], seed)
                for field in ("initial_parameters", "optimum", "reference"):
                    np.testing.assert_array_equal(source[field], other[field])
        error = float(row["mean_final_error"])
        paired.append({"workers": group[0], "topology": group[1], "noise_variance": group[2],
            "heterogeneity_variance": group[3], "dda_block_length": int(row["block_length"]),
            "dda_learning_rate": float(row["learning_rate"]), "dda_error": error,
            "dda_std": float(row["std_final_error"]),
            **{f"{label}_{metric}": float(baseline[name][field])
               for label, name in (("dsgd", "DSGD"), ("dat", "DAT-SGD"))
               for metric, field in (("error", "mean_final_error"), ("std", "std_final_error"), ("learning_rate", "learning_rate"))},
            "dsgd_over_dda": float(baseline["DSGD"]["mean_final_error"]) / error,
            "dat_over_dda": float(baseline["DAT-SGD"]["mean_final_error"]) / error})
    write_csv(output / "paired_comparison.csv", paired)
    scenarios = [(n, h) for n in config["noise_variances"] for h in config["heterogeneity_variances"]]
    for topology in config["topologies"]:
        figure, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
        for axis, (n, h) in zip(axes.flat, scenarios):
            rows = sorted((row for row in paired if row["topology"] == topology
                           and row["noise_variance"] == n and row["heterogeneity_variance"] == h), key=lambda row: row["workers"])
            means = []
            for label, name, color in (("dsgd", "DSGD", "tab:orange"), ("dat", "DAT-SGD", "tab:green"), ("dda", "DDA-SGD (0.9)", "tab:blue")):
                mean = np.asarray([row[f"{label}_error"] for row in rows])
                means.append(mean)
                axis.errorbar([row["workers"] for row in rows], mean,
                              yerr=[row[f"{label}_std"] for row in rows], label=name, color=color, marker="o", capsize=3)
            axis.set(yscale="log", xlabel="Workers", ylabel="Mean local squared error",
                     title=rf"$\sigma^2={n:g},\ \zeta^2={h:g}$")
            axis.set_xticks(config["workers"])
            set_error_limits(axis, means)
            axis.grid(alpha=.25)
        figure.suptitle(f"{topology} · {config['iterations']:,} gradient / gossip rounds · shared initialization\n"
                        "Rates selected across 3 seeds; DDA also selects block length B; bars are sample SD")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
                      bbox_to_anchor=(.5, .012))
        figure.subplots_adjust(left=.08, right=.99, bottom=.14, top=.84,
                               wspace=.22, hspace=.40)
        figure.savefig(output / f"final_error_{topology}.png", dpi=180)
        plt.close(figure)
    # Representative convergence panels use the selected final-error parameters
    # throughout each trajectory, never a pointwise minimum across rates.
    for internal in (False, True):
        workers = [m for m in (9, 25, 100) if m in config["workers"]]
        figure, axes = plt.subplots(len(workers), len(config["topologies"]), figsize=(12, 3.4 * len(workers)), squeeze=False)
        for i, m in enumerate(workers):
            for j, name in enumerate(config["topologies"]):
                axis, group = axes[i, j], (m, name, 1., 1.)
                dda_row = next(row for row in dda_rows if key(row) == group)
                plotted = []
                for label, path, row, is_dda, color in (
                    ("DSGD", dsgd, baseline_rows["DSGD"][group], False, "tab:orange"),
                    ("DAT-SGD", dat, baseline_rows["DAT-SGD"][group], False, "tab:green"),
                    (f"DDA-SGD, B={dda_row['block_length']}", dda, dda_row, True, "tab:blue")):
                    use_macro = is_dda and not internal and all(trial_path(path / "curves_macro", group[0], group[2], group[3],
                                              group[1], seed, int(row["block_length"])).exists() for seed in config["seeds"])
                    curves = []
                    for seed in config["seeds"]:
                        trial, index = selected_trial(path, group, row, seed, is_dda, macro=use_macro)
                        curves.append(trial["error"][index])
                        steps = trial["steps"]
                    mean = np.mean(curves, axis=0)
                    positive = steps > 0
                    if is_dda and not internal:
                        positive &= steps % int(row["block_length"]) == 0
                    plotted.append(mean[positive])
                    axis.plot(steps[positive], mean[positive], label=label, color=color)
                axis.set(xscale="log", yscale="log", xlabel="Gradient / gossip rounds per worker",
                         ylabel="Mean local squared error", title=f"M={m}, {name}")
                set_error_limits(axis, plotted)
                axis.grid(alpha=.25)
                axis.legend(fontsize=9)
        figure.suptitle("Paired convergence · σ²=ζ²=1 · mean over 3 seeds\n" + ("Internal gossip states; spikes are not completed block outputs" if internal else "DDA evaluated at completed block outputs; parameters selected by final error"))
        figure.tight_layout()
        figure.savefig(output / ("convergence_internal_gossip.png" if internal else "convergence.png"), dpi=180)
        plt.close(figure)
    counts = Counter(row["dda_block_length"] for row in paired)
    wins = {name: sum(row[f"{name}_over_dda"] > 1 for row in paired) for name in ("dsgd", "dat")}
    document = {"config": config, "dda_audit": audit, "baseline_audit": baseline_audits,
                "paired_configurations": len(paired), "dda_lower_error_counts": wins,
                "selected_block_lengths": dict(counts),
                "source_config_sha256": {name: hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
                                         for name, path in (("dda", dda), ("dsgd", dsgd), ("dat", dat))}}
    if (dda / "curves_macro" / "audit.json").exists():
        document["verified_macro_trajectories"] = json.loads((dda / "curves_macro" / "audit.json").read_text())["verified_trajectories"]
    (output / "audit.json").write_text(json.dumps(document, indent=2) + "\n")
    lines = ["# Fixed-momentum DDA-SGD evaluation", "",
        "Implemented from `body.tex` Algorithm 1. This is a practical constant-momentum variant, not the theorem's scheduled parameters.", "",
        "Optimization momentum m=0.9, theta=0.1; compensated-query coefficient m(1+m)=1.71 (m_0=0 at startup). Gossip beta=0.9, alpha=0.5, with restart at each block. The grid's eta denotes the effective primal step; the dual step is eta/theta. The unmixed X is used in the primal update, and the output is the mixed primal, exactly as in the manuscript.", "",
        f"Each selected run uses {config['iterations']:,} gradient samples per worker and exactly that many one-vector gossip rounds. B final samples are charged but unused in a terminal gossip block, so there are K/B-1 actual primal updates. DSGD gossips one vector per round; DAT-SGD gossips two. Equal rounds/sample budgets do not imply equal runtime, payload, or number of primal updates.", "",
        f"Dimension {config['dimension']}; workers {config['workers']}; four variance settings; seeds {config['seeds']}; common standard-normal initialization. Data, initial points, optima and chronological Gaussian noise streams are paired. DDA grid: B={config['block_lengths']}, eta={config['learning_rates']}. One (B, eta) is selected per configuration by mean final error across seeds. Baselines select one eta over the same seven-rate grid. DDA receives a larger tuning budget; three training seeds alone are not a generalization test.", "",
        f"DDA has lower selected final error than DSGD in {wins['dsgd']}/{len(paired)} configurations and DAT-SGD in {wins['dat']}/{len(paired)} configurations. Selected B counts: {dict(sorted(counts.items()))}.", "",
        (f"The [fresh-seed evaluation]({validation}) freezes these parameters before evaluating separate seeds."
         if validation else "Fresh-seed evaluation is reported separately; the values below use the three tuning seeds."), "",
        "| Workers | Graph | DDA B | DDA eta | DDA error | DSGD / DDA | DAT / DDA |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in paired:
        if row["noise_variance"] == 1 and row["heterogeneity_variance"] == 1:
            lines.append(f"| {row['workers']} | {row['topology']} | {row['dda_block_length']} | {row['dda_learning_rate']:g} | {row['dda_error']:.5g} | {row['dsgd_over_dda']:.3g} | {row['dat_over_dda']:.3g} |")
    lines += ["", "Ratios above one favor DDA. Raw errors, rates, block lengths and sample standard deviations for all configurations are in [paired_comparison.csv](paired_comparison.csv).", "",
        "The comparison uses last-iterate DSGD, DAT's final averaged query, and DDA's final mixed primal. It does not compare with time-averaged DSGD. Changing B also changes minibatching and the number of optimization updates; this comparison alone cannot attribute any benefit specifically to the two acceleration mechanisms.", "",
        "Ring and torus are fixed symmetric graphs. The directed one-peer exponential graph is excluded because it violates this algorithm's assumptions. Torus uses the existing distinct-neighbor convention at M=4.", "",
        f"Numerical audit: {audit['seed_block_files_checked']} DDA seed/block files; {audit['completed_full_budget_candidates']} candidates completed without triggering the divergence threshold and {audit['divergent_candidates']} were terminated. This completion count is not a mathematical stability guarantee. Final metrics were recomputed from saved output states, all {len(dda_rows)} joint selections were checked, both baseline grids were audited, and every selected problem and initial point was checked for equality. See [audit.json](audit.json).", "",
        "DDA convergence is plotted only at completed macro-block boundaries, when the mixed primal is available. Intermediate gossip states can have large periodic disagreement and are not the completed algorithm outputs. When present, dense macro trajectories preserve and verify every original recorded checkpoint and final state; their audit is saved under `curves_macro/audit.json` in the source DDA run directory. Internal gossip states are retained separately in [convergence_internal_gossip.png](convergence_internal_gossip.png).", "",
        "![Ring](final_error_ring.png)", "", "![Torus](final_error_torus_unique.png)", "", "![Convergence](convergence.png)", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dda", type=Path, required=True)
    parser.add_argument("--dsgd", type=Path, required=True)
    parser.add_argument("--dat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation", help="Relative link to the matching frozen-parameter evaluation report")
    args = parser.parse_args()
    print(json.dumps(compare(args.dda, args.dsgd, args.dat, args.output, args.validation), indent=2))


if __name__ == "__main__":
    main()
