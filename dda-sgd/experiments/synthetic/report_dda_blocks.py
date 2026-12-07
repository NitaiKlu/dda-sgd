"""Summarize the B versus optimization-update tradeoff at a fixed round budget."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .compare_algorithms import key, read_rows
from .compare_dda import audit_dda
from .run import write_csv


def report(source, previous, comparison, output):
    output.mkdir(parents=True, exist_ok=True)
    config, selected, audit = audit_dda(source)
    old_config, old_selected, old_audit = audit_dda(previous)
    selected = {key(row): row for row in selected}
    old_selected = {key(row): row for row in old_selected}
    for field, value in config.items():
        if field != "block_lengths" and old_config[field] != value:
            raise ValueError(f"previous grid differs in {field}")
    grouped = defaultdict(list)
    for row in read_rows(source / "candidates.csv"):
        grouped[(key(row), int(row["block_length"]), float(row["learning_rate"]))].append(row)
    per_b = []
    for group in selected:
        for b in config["block_lengths"]:
            choices = []
            for rate in config["learning_rates"]:
                rows = grouped[group, b, rate]
                if len(rows) != len(config["seeds"]):
                    raise ValueError("incomplete per-B seed grid")
                choices.append((np.mean([float(row["final_error"]) for row in rows]), rate, rows))
            error, rate, rows = min(choices, key=lambda entry: entry[0])
            errors = np.asarray([float(row["final_error"]) for row in rows])
            scale = float(errors.max())
            # Completed but enormous errors can overflow a naive squared
            # deviation, despite their standard deviation being representable.
            std = (np.std(errors / scale, ddof=1) * scale if scale > 0 else 0.) if np.isfinite(error) else np.inf
            per_b.append({"workers": group[0], "topology": group[1], "noise_variance": group[2],
                "heterogeneity_variance": group[3], "block_length": b,
                "update_blocks": config["iterations"] // b - 1,
                "learning_rate": rate, "mean_final_error": error,
                "std_final_error": std,
                "mean_average_error": np.mean([float(row["final_average_error"]) for row in rows]),
                "mean_consensus": np.mean([float(row["final_consensus"]) for row in rows]),
                "status": "ok" if np.isfinite(error) else "all_rates_diverged"})
    write_csv(output / "best_per_block.csv", per_b)
    paired = {key(row): row for row in read_rows(comparison / "paired_comparison.csv")}
    changes = []
    for group, row in selected.items():
        old = old_selected[group]
        changes.append({"workers": group[0], "topology": group[1], "noise_variance": group[2],
            "heterogeneity_variance": group[3], "old_block_length": int(old["block_length"]),
            "new_block_length": int(row["block_length"]),
            "old_error": float(old["mean_final_error"]), "new_error": float(row["mean_final_error"]),
            "old_over_new": float(old["mean_final_error"]) / float(row["mean_final_error"]),
            "dat_over_new": float(paired[group]["dat_over_dda"]),
            "dsgd_over_new": float(paired[group]["dsgd_over_dda"])})
    write_csv(output / "against_previous_grid.csv", changes)
    metadata = json.loads((source / "config.json").read_text())
    for filename, provenance in metadata.get("reused_trials", {}).items():
        digest = hashlib.sha256((source / filename).read_bytes()).hexdigest()
        if digest != provenance["sha256"]:
            raise ValueError("reused trial differs from its recorded source hash")
    counts = Counter(int(row["block_length"]) for row in selected.values())
    document = {"new_grid_audit": audit, "previous_grid_audit": old_audit,
        "selected_block_lengths": dict(sorted(counts.items())),
        "reused_files_checked": len(metadata.get("reused_trials", {})),
        "previous_lower_error_count": sum(row["old_over_new"] < 1 for row in changes),
        "new_lower_error_count": sum(row["old_over_new"] > 1 for row in changes),
        "new_beats_dat_count": sum(row["dat_over_new"] > 1 for row in changes),
        "new_beats_dsgd_count": sum(row["dsgd_over_new"] > 1 for row in changes)}
    (output / "block_audit.json").write_text(json.dumps(document, indent=2) + "\n")
    lookup = {(key(row), row["block_length"]): row for row in per_b}
    scenarios = [(n, h) for n in config["noise_variances"] for h in config["heterogeneity_variances"]]
    for name in config["topologies"]:
        figure, axes = plt.subplots(2, 2, figsize=(11, 8), squeeze=False)
        for axis, (n, h) in zip(axes.flat, scenarios):
            for worker_index, m in enumerate(config["workers"]):
                values = np.asarray([lookup[((m, name, n, h), b)]["mean_final_error"] for b in config["block_lengths"]])
                plotted = np.where(np.isfinite(values) & (values <= 1000), values, np.nan)
                line, = axis.loglog(config["block_lengths"], plotted, "o-", label=f"M={m}")
                for marker, mask in (("^", np.isfinite(values) & (values > 1000)), ("x", ~np.isfinite(values))):
                    # Offset capped symbols slightly so different workers'
                    # failure markers do not conceal one another.
                    marker_x = np.asarray(config["block_lengths"])[mask] * 10 ** (.035 * (worker_index - 2))
                    axis.scatter(marker_x, np.full(mask.sum(), 1000),
                                 marker=marker, color=line.get_color(), s=45)
            axis.set_title(f"σ²={n:g}, ζ²={h:g}")
            axis.set_xlabel("Block length B")
            axis.set_ylabel("Mean final local squared error")
            axis.set_xticks(config["block_lengths"], labels=[str(b) for b in config["block_lengths"]])
            axis.set_ylim(1e-10, 1e4)
            axis.grid(True, which="both", alpha=.2)
            axis.legend(fontsize=8)
        figure.suptitle(f"{name}: best learning rate separately for each B\n"
                       f"{config['iterations']:,} rounds; both momenta 0.9; mean of three tuning seeds\n"
                       "Symbols at error=1000: triangle = error > 1000; cross = all rates diverged")
        figure.tight_layout()
        figure.savefig(output / f"block_sensitivity_{name}.png", dpi=180)
        plt.close(figure)
    lines = ["# DDA-SGD block-length sweep", "",
        f"B={config['block_lengths']}, seven original learning rates, all 40 graph/worker/variance configurations, seeds 0–2. Both momenta remain 0.9; all other numerical settings match the earlier sweep. These are tuning-seed results.", "",
        f"Each trial has {config['iterations']:,} allocated gradient samples and one-vector gossip rounds per worker. The B terminal samples are unused; optimization-update counts are " +
        ", ".join(f"B={b}: {config['iterations']//b-1:,}" for b in config['block_lengths']) + ".", "",
        f"Selected B counts: {dict(sorted(counts.items()))}. The new grid beats DAT in {document['new_beats_dat_count']}/40 configurations and DSGD in {document['new_beats_dsgd_count']}/40. Compared with the previous B={old_config['block_lengths']} grid, the new grid has lower error in {document['new_lower_error_count']}/40 and higher error in {document['previous_lower_error_count']}/40; the remaining configurations tie. The grids are evaluated separately; " +
        ("B=500 is retained in the new grid." if 500 in config['block_lengths'] else "B=500 is absent from the new grid."), "",
        "The table gives the best mean error at each B after selecting its learning rate; inf means every rate has at least one divergent seed. In the plots, triangles at 1000 mark finite errors exceeding the plotted range; crosses mark all-rate failure. Exact values, ratios and all four variance settings are saved in [best_per_block.csv](best_per_block.csv) and [against_previous_grid.csv](against_previous_grid.csv).", "",
        "| Workers | Graph | " + " | ".join(f"B={b}" for b in config['block_lengths']) + " | Selected B |",
        "| " + " | ".join(["---"] * (len(config['block_lengths']) + 3)) + " |"]
    for group, row in selected.items():
        if group[2:] != (1., 1.):
            continue
        values = [lookup[group, b]["mean_final_error"] for b in config["block_lengths"]]
        lines.append(f"| {group[0]} | {group[1]} | " + " | ".join(f"{value:.4g}" for value in values) +
                     f" | {row['block_length']} |")
    lines += ["", f"Simulation uses the previously verified polynomial recurrence for long blocks, retaining the same charged communication protocol and chronological noise. {document['reused_files_checked']} precisely paired existing seed/B files were reused and verified against recorded SHA-256 hashes; short new blocks use explicit gossip. Audits recompute errors from saved final states and check joint B/rate selection. See [block_audit.json](block_audit.json).", "",
        "Larger B can improve gossip and reduces minibatch noise, but leaves fewer optimization updates. This sweep changes all three together and does not isolate their individual effects. " +
        f"B={max(config['block_lengths'])} leaves {config['iterations']//max(config['block_lengths'])-1} updates, and {max(config['block_lengths'])/config['iterations']:.1%} of the gradient budget belongs to the terminal block.", "",
        "[Paired baseline comparison](REPORT.md).", "",
        "![Ring](block_sensitivity_ring.png)", "", "![Torus](block_sensitivity_torus_unique.png)", ""]
    (output / "BLOCK_LENGTH_REPORT.md").write_text("\n".join(lines))
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous", "comparison", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.source, args.previous, args.comparison, args.output), indent=2))


if __name__ == "__main__":
    main()
