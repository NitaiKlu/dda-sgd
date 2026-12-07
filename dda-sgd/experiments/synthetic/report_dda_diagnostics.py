"""Separate minibatch-pipeline ablation and longer-block boundary diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..common.topologies import Topology
from .compare_algorithms import key, read_rows
from .compare_dda import audit_dda
from .run import write_csv


def gossip_spectrum(config, blocks):
    records = []
    for m in config["workers"]:
        for name in config["topologies"]:
            eigenvalues = np.linalg.eigvalsh(Topology(name, m).mix(np.eye(m), 0))[:-1]
            h = 1 - config["gossip_stepsize"] + config["gossip_stepsize"] * eigenvalues
            beta = config["gossip_momentum"]
            previous, current = np.ones_like(h), np.ones_like(h)
            for b in range(1, max(blocks) + 1):
                previous, current = current, h * ((1 + beta) * current - beta * previous)
                if b in blocks:
                    records.append({"workers": m, "topology": name, "block_length": b,
                        "spectral_gap": float(1 - eigenvalues.max()),
                        "gossip_disagreement_operator_norm": float(abs(current).max()),
                        "minimum_polynomial_eigenvalue": float(current.min()),
                        "maximum_polynomial_eigenvalue": float(current.max())})
    return records


def report(main, control, boundary, dat, output):
    config, main_rows, main_audit = audit_dda(main)
    control_config, control_rows, control_audit = audit_dda(control)
    boundary_config, boundary_rows, boundary_audit = audit_dda(boundary)
    if control_config["optimization_momentum"] != 0 or control_config["gossip_momentum"] != 0:
        raise ValueError("control must disable both accelerations")
    for other in (control_config, boundary_config):
        for field in ("dimension", "iterations", "initialization", "seeds", "learning_rates", "gossip_stepsize"):
            if other[field] != config[field]:
                raise ValueError("unpaired diagnostic configuration")
    if control_config["block_lengths"] != config["block_lengths"]:
        raise ValueError("unaccelerated control must retune the same B/rate grid")
    for field in ("optimization_momentum", "gossip_momentum"):
        if boundary_config[field] != config[field]:
            raise ValueError("boundary diagnostic must keep both momenta fixed")
    source = {key(row): row for row in main_rows}
    dat_rows = {key(row): row for row in read_rows(dat / "summary.csv")}
    controls = []
    for row in control_rows:
        group = key(row)
        primary = source[group]
        controls.append({"workers": group[0], "topology": group[1], "noise_variance": group[2],
            "heterogeneity_variance": group[3], "dda_B": int(primary["block_length"]),
            "dda_eta": float(primary["learning_rate"]), "dda_error": float(primary["mean_final_error"]),
            "control_B": int(row["block_length"]), "control_eta": float(row["learning_rate"]),
            "control_error": float(row["mean_final_error"]),
            "control_over_dda": float(row["mean_final_error"]) / float(primary["mean_final_error"])})
    boundaries = []
    for row in boundary_rows:
        group = key(row)
        primary, baseline = source[group], dat_rows[group]
        boundaries.append({"workers": group[0], "topology": group[1], "noise_variance": group[2],
            "heterogeneity_variance": group[3], "initial_grid_B": int(primary["block_length"]),
            "initial_grid_eta": float(primary["learning_rate"]), "initial_grid_error": float(primary["mean_final_error"]),
            "boundary_B": int(row["block_length"]), "boundary_eta": float(row["learning_rate"]),
            "boundary_error": float(row["mean_final_error"]),
            "initial_over_boundary": float(primary["mean_final_error"]) / float(row["mean_final_error"]),
            "dat_error": float(baseline["mean_final_error"]),
            "dat_over_boundary": float(baseline["mean_final_error"]) / float(row["mean_final_error"])})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "unaccelerated_control.csv", controls)
    write_csv(output / "longer_block.csv", boundaries)
    (output / "audit.json").write_text(json.dumps({"main": main_audit, "control": control_audit,
         "boundary": boundary_audit, "protocol": "separate diagnostics; original grid and selected hyperparameters retained"}, indent=2) + "\n")
    lines = ["# DDA-SGD controls and block-length sensitivity", "",
        "The unaccelerated control uses the same delayed minibatch/gossip pipeline and one-vector-per-micro-round budget, but optimization momentum and gossip momentum are both zero. Thus theta=1 and the dual step equals the effective primal rate. Both B and eta are retuned over the same initial grid. It retains minibatching and gossip interleaving; it is not ordinary last-iterate DSGD.", "",
        "| Workers | Graph | DDA B / eta | Control B / eta | DDA error | Control error | Control / DDA |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in controls:
        lines.append(f"| {row['workers']} | {row['topology']} | {row['dda_B']} / {row['dda_eta']:g} | {row['control_B']} / {row['control_eta']:g} | {row['dda_error']:.5g} | {row['control_error']:.5g} | {row['control_over_dda']:.3g} |")
    lines += ["", "Ratios above one favor DDA. This is the σ²=ζ²=1 setting with the original three tuning seeds, not held-out evaluation. A small ratio improvement or a control win shows that batching/mixing between updates can explain substantial gains over ordinary DSGD/DAT; the main comparison alone does not isolate acceleration. The control changes both momentum mechanisms together and cannot separate their individual contributions.", "",
        "## Additional B=1000 check on the 100-worker ring", "",
        "This was added after the initial grid selected its largest B. Both momenta remain 0.9; only the longer block and the same seven rates are evaluated. It is a separate, adaptively chosen sensitivity diagnostic and does not replace the initial grid or change its frozen-parameter validation.", "",
        "| σ² | ζ² | Initial selected B | Initial grid error | B=1000 eta | B=1000 error | Initial / boundary | DAT / boundary |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in boundaries:
        lines.append(f"| {row['noise_variance']:g} | {row['heterogeneity_variance']:g} | {row['initial_grid_B']} | {row['initial_grid_error']:.5g} | {row['boundary_eta']:g} | {row['boundary_error']:.5g} | {row['initial_over_boundary']:.3g} | {row['dat_over_boundary']:.3g} |")
    spectrum = gossip_spectrum(config, set(config["block_lengths"]) | set(boundary_config["block_lengths"]))
    (main / "gossip_spectrum.json").write_text(json.dumps(spectrum, indent=2) + "\n")
    ring = {row["block_length"]: row for row in spectrum if row["workers"] == 100 and row["topology"] == "ring"}
    lines += ["", f"For the 100-worker ring, the exact disagreement operator norm of a restarted gossip block at beta=0.9 and alpha=0.5 is {ring[500]['gossip_disagreement_operator_norm']:.6g} at B=500 and {ring[1000]['gossip_disagreement_operator_norm']:.6g} at B=1000. These are spectral calculations of the actual recurrence, not fits to final errors. At M≤49, B=500 already makes the ring operator norm ≤1.7e-10; the torus norm is ≤2.2e-16 even at M=100. Fixing momentum therefore does not remove the network dependence of the required block length.", "",
        "All diagnostics have the same shared initialization and total 100,000 gradient/gossip-round budget as the primary experiment. Raw candidate grids, states, trajectories and divergence rounds remain in their source run directories. [Diagnostic audits](audit.json), [control values](unaccelerated_control.csv), [longer-block values](longer_block.csv).", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
    return controls, boundaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main", "control", "boundary", "dat", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report(args.main, args.control, args.boundary, args.dat, args.output)


if __name__ == "__main__":
    main()
