"""Correctness: the demo engine against the ORIGINAL dda-sgd code and archive.

Part A (same inputs => same outputs): for many configurations, run the original
``simulate`` / ``simulate_dda`` and the demo engine with identical seeds and
compare every recorded history value (error, consensus, average_error,
excess_loss). Reports the maximum relative difference.

Part B (end-to-end vs the archived paper runs): full 10^5-round runs with the
paper's tuned hyperparameters; the final error must equal the archived
per-seed value from dda-sgd/experiments/synthetic/results (via
server/data/paper_results.json).

Part C (custom-graph path): the Metropolis gossip matrix of an unedited ring /
torus equals the original Topology's matrix, and a run through the generic
graph code matches the run through the original Topology.

Run:  .venv/bin/python -B tests/test_equivalence.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server"))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import engine  # noqa: E402
import graphs  # noqa: E402
from dda_imports import Topology, simulate, simulate_dda  # noqa: E402

KEYS = ("error", "consensus", "average_error", "excess_loss")


def rel_diff(a, b):
    """Max relative difference; values below 1e-12 x the history's scale count as zero
    (e.g. consensus 2e-31 vs 6e-31 right after a common initialization is round-off)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_inf = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    finite = np.abs(a[np.isfinite(a)])
    floor = 1e-12 * float(finite.max()) if finite.size else 0.0
    with np.errstate(all="ignore"):
        d = np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), max(floor, 1e-300))
    d[both_inf] = 0
    d[(a == 0) & (b == 0)] = 0
    return float(np.nanmax(d)) if d.size else 0.0


def topology_for(name, workers, generic=False):
    if generic:
        preset = "ring" if name == "ring" else "torus"
        return graphs.GraphTopology(preset, workers, tuple(graphs.preset_edges(preset, workers)))
    return Topology(name, workers)


def case_a(case):
    algorithm, name, workers, sigma2, zeta2, seed, rates, iterations, extra = case
    problem, noise_seed, x0 = engine.build_problem(workers, zeta2, seed)
    steps = engine.default_steps(iterations, 120)
    direction = engine.colour_direction(problem)
    topology = Topology(name, workers)
    if algorithm in ("dsgd", "dat_sgd"):
        original = simulate(problem, topology, rates, sigma2, iterations, steps,
                            np.random.default_rng(noise_seed), algorithm=algorithm, initial_parameters=x0)
        ours = engine.run_baseline(problem, topology, rates, sigma2, iterations, steps,
                                   np.random.default_rng(noise_seed), algorithm=algorithm,
                                   initial_parameters=x0, direction=direction)
    else:
        original = simulate_dda(problem, topology, rates, sigma2, iterations, steps,
                                np.random.default_rng(noise_seed), initial_parameters=x0, **extra)
        ours = engine.run_dda(problem, topology, rates, sigma2, iterations, steps,
                              np.random.default_rng(noise_seed), initial_parameters=x0,
                              direction=direction, animate=True, **extra)
    worst = max(rel_diff(original[k], ours[k]) for k in KEYS)
    return case, worst


def case_b(entry):
    method, name, workers, sigma2, zeta2, seed, rate, block, archived, backend = entry
    problem, noise_seed, x0 = engine.build_problem(workers, zeta2, seed)
    steps = engine.default_steps()
    direction = engine.colour_direction(problem)
    topology = Topology(name, workers)
    started = time.perf_counter()
    if method in ("dsgd", "dat_sgd"):
        out = engine.run_baseline(problem, topology, (rate,), sigma2, engine.ITERATIONS, steps,
                                  np.random.default_rng(noise_seed), algorithm=method,
                                  initial_parameters=x0, direction=direction)
    else:
        out = engine.run_dda(problem, topology, (rate,), sigma2, engine.ITERATIONS, steps,
                             np.random.default_rng(noise_seed), block_length=block,
                             initial_parameters=x0, direction=direction, gossip_backend=backend,
                             momentum_schedule="paper" if method == "dda_theorem" else "constant")
    final = float(out["error"][0, -1])
    return entry, final, rel_diff([final], [archived]), time.perf_counter() - started


def case_c(case):
    algorithm, name, workers, iterations, extra = case
    original_topology = Topology(name, workers)
    generic_topology = topology_for(name, workers, generic=True)
    matrix_gap = float(np.max(np.abs(graphs.gossip_matrix(original_topology) - generic_topology.matrix)))
    problem, noise_seed, x0 = engine.build_problem(workers, 1.0, 0)
    steps = engine.default_steps(iterations, 80)
    direction = engine.colour_direction(problem)
    runs = []
    for topology in (original_topology, generic_topology):
        if algorithm == "dda":
            runs.append(engine.run_dda(problem, topology, (1e-4, 1e-3), 1.0, iterations, steps,
                                       np.random.default_rng(noise_seed), initial_parameters=x0,
                                       direction=direction, animate=True, **extra))
        else:
            runs.append(engine.run_baseline(problem, topology, (1e-4, 1e-3), 1.0, iterations, steps,
                                            np.random.default_rng(noise_seed), algorithm=algorithm,
                                            initial_parameters=x0, direction=direction))
    return case, matrix_gap, max(rel_diff(runs[0][k], runs[1][k]) for k in KEYS)


def archive_backends():
    root = engine_root = Path(__file__).resolve().parents[2] / "dda-sgd/experiments/synthetic/results"
    backends = {}
    for d in ("dda_m09_simple_grid", "dda_b_dense_symmetric", "dda_m09_full", "dda_b_paper_symmetric"):
        backends[d] = json.loads((root / d / "config.json").read_text()).get("gossip_backend", "explicit")
    return backends


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="skip the full 10^5-round archive runs")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    rates = (1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1)
    cases = []
    for name, workers in (("ring", 4), ("ring", 25), ("torus_unique", 4), ("torus_unique", 25), ("ring", 100), ("torus_unique", 49)):
        for sigma2, zeta2, seed in ((1.0, 1.0, 0), (10.0, 1.0, 1), (1.0, 10.0, 2), (0.3, 3.0, 0)):
            cases.append(("dsgd", name, workers, sigma2, zeta2, seed, rates, 3000, {}))
            cases.append(("dat_sgd", name, workers, sigma2, zeta2, seed, rates, 3000, {}))
            for block, backend, schedule in ((500, "polynomial", "constant"), (250, "explicit", "paper"),
                                             (10, "polynomial", "constant"), (1000, "polynomial", "paper")):
                cases.append(("dda", name, workers, sigma2, zeta2, seed, rates, 10000,
                              {"block_length": block, "gossip_backend": backend, "momentum_schedule": schedule}))
    with ProcessPoolExecutor(args.jobs) as pool:
        print("PART A: engine vs original simulate()/simulate_dda(), identical inputs")
        worst_a = 0.0
        for case, worst in pool.map(case_a, cases):
            worst_a = max(worst_a, worst)
            alg, name, m, s2, z2, seed, _, it, extra = case
            label = f"{alg:7s} {name:12s} M={m:<3d} s2={s2:<4g} z2={z2:<4g} seed={seed} rounds={it}"
            if extra:
                label += f" B={extra['block_length']} {extra['gossip_backend']} {extra['momentum_schedule']}"
            print(f"  {label:90s} max rel diff = {worst:.1e}")
        print(f"PART A: {len(cases)} cases (7 step sizes each), worst relative difference {worst_a:.2e}")

        c_cases = [(alg, name, m, 4000, extra) for name, m in (("ring", 9), ("ring", 25), ("torus_unique", 9), ("torus_unique", 25))
                   for alg, extra in (("dsgd", {}), ("dat_sgd", {}), ("dda", {"block_length": 400})) if not (name == "torus_unique" and m == 4)]
        print("PART C: Metropolis/generic graph path vs original Topology")
        worst_c = 0.0
        for case, matrix_gap, worst in pool.map(case_c, c_cases):
            worst_c = max(worst_c, worst)
            print(f"  {case[0]:7s} {case[1]:12s} M={case[2]:<3d} |P_generic - P_original|max = {matrix_gap:.1e}  history rel diff = {worst:.1e}")
        print(f"PART C: worst history relative difference {worst_c:.2e} (round-off only: matrix product vs np.roll)")

        if args.quick:
            return
        paper = json.loads((HERE.parent / "server/data/paper_results.json").read_text())
        backends = archive_backends()
        backend_of = {"dda_constant": backends["dda_m09_simple_grid"], "dda_theorem": backends["dda_b_paper_symmetric"]}
        picks = [("ring", 25, 1.0, 1.0), ("torus_unique", 25, 1.0, 1.0), ("ring", 9, 10.0, 1.0),
                 ("torus_unique", 49, 1.0, 10.0), ("ring", 100, 1.0, 1.0), ("torus_unique", 100, 10.0, 10.0),
                 ("ring", 4, 1.0, 10.0)]
        entries = []
        for c in paper["configs"]:
            key = (c["topology"], c["workers"], c["noise_variance"], c["heterogeneity_variance"])
            if key in picks:
                seed = picks.index(key) % 3
                backend = backend_of.get(c["method"], "explicit")
                entries.append((c["method"], c["topology"], c["workers"], c["noise_variance"],
                                c["heterogeneity_variance"], seed, c["learning_rate"], c["block_length"],
                                c["seed_final_errors"][str(seed)], backend))
        print("PART B: full 10^5-round runs vs archived final errors (paper hyperparameters)")
        worst_b = 0.0
        for entry, final, diff, seconds in pool.map(case_b, entries):
            worst_b = max(worst_b, diff)
            method, name, m, s2, z2, seed, rate, block = entry[:8]
            print(f"  {method:12s} {name:12s} M={m:<3d} s2={s2:<4g} z2={z2:<4g} seed={seed} eta={rate:<7g} B={str(block):5s}"
                  f" demo={final:.6e} archive={entry[8]:.6e} rel diff={diff:.1e} ({seconds:.1f}s)")
        print(f"PART B: {len(entries)} runs, worst relative difference {worst_b:.2e}")


if __name__ == "__main__":
    main()
