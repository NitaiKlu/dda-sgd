"""Re-record selected DDA runs at every completed macro block; verify originals."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import numpy as np

from ..common.topologies import Topology
from .dda_run import simulate_dda, trial_path
from .problem import LeastSquares
from .validate_dda import key, read_rows


def record(task):
    config, source, output, row, seed = task
    m, name, n, h = key(row)
    b, rate = int(row["block_length"]), float(row["learning_rate"])
    original_path = trial_path(source, m, n, h, name, seed, b)
    destination = trial_path(output, m, n, h, name, seed, b)
    with np.load(original_path) as saved:
        original = {key: saved[key].copy() for key in saved.files}
    index = int(np.flatnonzero(original["learning_rates"] == rate)[0])
    steps = np.unique(np.r_[original["steps"], np.arange(0, config["iterations"] + 1, b)])
    if destination.exists():
        with np.load(destination) as saved:
            dense = {key: saved[key].copy() for key in saved.files}
    else:
        data_seed, noise_seed, _ = np.random.SeedSequence([seed, m, config["dimension"]]).spawn(3)
        problem = LeastSquares.sample(m, config["dimension"], h, np.random.default_rng(data_seed))
        dense = simulate_dda(problem, Topology(name, m), (rate,), n, config["iterations"], steps,
            np.random.default_rng(noise_seed), block_length=b, initial_parameters=original["initial_parameters"],
            optimization_momentum=config["optimization_momentum"], gossip_momentum=config["gossip_momentum"],
            gossip_stepsize=config["gossip_stepsize"], gossip_backend="polynomial")
        dense["source_npz_sha256"] = np.asarray(hashlib.sha256(original_path.read_bytes()).hexdigest())
    np.testing.assert_array_equal(dense["steps"], steps)
    np.testing.assert_array_equal(dense["learning_rates"], [rate])
    if int(dense["block_length"]) != b or dense["diverged_at"][0] != -1:
        raise ValueError("macro rerun has incorrect B or diverged")
    if str(dense["source_npz_sha256"]) != hashlib.sha256(original_path.read_bytes()).hexdigest():
        raise ValueError("macro rerun belongs to a different source trial")
    positions = np.searchsorted(steps, original["steps"])
    for metric in ("error", "average_error", "consensus", "excess_loss"):
        np.testing.assert_allclose(dense[metric][0, positions], original[metric][index], rtol=1e-8, atol=1e-12)
    for state in ("final_parameters", "final_primal_parameters", "final_dual_parameters", "final_query_parameters"):
        np.testing.assert_allclose(dense[state][0], original[state][index], rtol=1e-8, atol=1e-11)
    for field in ("optimum", "reference", "initial_parameters"):
        np.testing.assert_array_equal(dense[field], original[field])
    if not destination.exists():
        temporary = destination.with_suffix(".tmp.npz")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **dense)
        temporary.replace(destination)
    return {"group": list(key(row)), "seed": seed, "block_length": b, "learning_rate": rate,
            "completed_macro_outputs": config["iterations"] // b, "source_npz_sha256": str(dense["source_npz_sha256"])}


def run(source, workers=(9, 25, 100), jobs=4):
    config = json.loads((source / "config.json").read_text())["config"]
    rows = [row for row in read_rows(source / "summary.csv") if int(row["workers"]) in workers
            and float(row["noise_variance"]) == 1 and float(row["heterogeneity_variance"]) == 1]
    expected = {(m, name, 1., 1.) for m in workers for name in config["topologies"]}
    if {key(row) for row in rows} != expected:
        raise ValueError("selected macro-curve groups are incomplete")
    output = source / "curves_macro"
    (output / "trials").mkdir(parents=True, exist_ok=True)
    metadata = {"source_config": config, "groups": [list(key(row)) for row in rows],
                "recording": "all original micro checkpoints plus every completed macro block",
                "protocol": "selected B and rate unchanged; original checkpoints and all four final states verified"}
    if (output / "config.json").exists() and json.loads((output / "config.json").read_text()) != metadata:
        raise ValueError("existing macro curves use a different experiment")
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    tasks = [(config, source, output, row, seed) for row in rows for seed in config["seeds"]]
    checks = []
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        for future in as_completed([executor.submit(record, task) for task in tasks]):
            checks.append(future.result())
            print(f"Verified macro trajectories: {len(checks)}/{len(tasks)}", flush=True)
    (output / "audit.json").write_text(json.dumps({"verified_trajectories": len(checks),
         "checks": sorted(checks, key=lambda row: (*row["group"], row["seed"]))}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=[9, 25, 100])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.results, tuple(args.workers), args.jobs)


if __name__ == "__main__":
    main()
