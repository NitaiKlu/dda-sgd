"""Re-run selected DAT-SGD rates with dense logging and verify original checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path

import numpy as np

from ..common.topologies import Topology
from .problem import LeastSquares
from .run import record_steps, simulate, stem


def record_trial(task):
    source, output, config, points, row, seed = task
    workers, noise, heterogeneity = int(row["workers"]), float(row["noise_variance"]), float(row["heterogeneity_variance"])
    rate, topology = float(row["learning_rate"]), row["topology"]
    filename = stem(workers, noise, heterogeneity, topology, seed) + ".npz"
    path = output / filename
    if path.exists():
        with np.load(path) as saved:
            if saved["learning_rates"].tolist() != [rate]:
                raise ValueError("Dense cache rate does not match selected rate")
        return filename, True
    with np.load(source / "trials" / filename) as original:
        index = int(np.flatnonzero(original["learning_rates"] == rate)[0])
        old = {key: original[key].copy() for key in original.files}
    data_seed, noise_seed = np.random.SeedSequence([seed, workers, config["dimension"]]).spawn(2)
    problem = LeastSquares.sample(workers, config["dimension"], heterogeneity, np.random.default_rng(data_seed))
    steps = np.unique(np.concatenate((record_steps(config["iterations"], points), old["steps"],
                                      [100, 1000, 10000, config["iterations"]])))
    steps = steps[steps <= config["iterations"]]
    result = simulate(problem, Topology(topology, workers), (rate,), noise, config["iterations"], steps,
                      np.random.default_rng(noise_seed), algorithm=config["algorithm"],
                      initial_parameters=old["initial_parameters"])
    positions = np.searchsorted(steps, old["steps"])
    for key in ("error", "average_error", "consensus", "excess_loss"):
        np.testing.assert_allclose(result[key][0, positions], old[key][index], rtol=1e-8, atol=1e-16)
    for key in ("final_parameters", "final_latent_parameters"):
        if key in result:
            np.testing.assert_allclose(result[key][0], old[key][index], rtol=1e-8, atol=1e-12)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **result)
    temporary.replace(path)
    return filename, False


def record(results: Path, points: int, jobs: int, resume: bool = False):
    metadata = json.loads((results / "config.json").read_text())
    config = metadata["config"]
    with (results / "summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected_groups = len(config["workers"]) * len(config["topologies"]) * len(config["noise_variances"]) * len(config["heterogeneity_variances"])
    if len(rows) != expected_groups or any(row["status"] != "ok" for row in rows):
        raise ValueError("Finish the full sweep before recording selected trajectories")
    if points < 1 or jobs < 1:
        raise ValueError("points and jobs must be positive")
    selected = [row for row in rows if int(row["workers"]) in (9, 25, 100)]
    expected = {"source_config": config, "record_points": points, "workers": [9, 25, 100],
                "selected_rates": [{key: row[key] for key in ("workers", "topology", "noise_variance",
                                                              "heterogeneity_variance", "learning_rate")} for row in selected]}
    output = results / "curves_dense"
    if resume:
        if json.loads((output / "config.json").read_text()) != expected:
            raise ValueError("Dense resume requires identical selection and recording configuration")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Dense output exists; use --resume")
        output.mkdir(exist_ok=True)
        (output / "config.json").write_text(json.dumps(expected, indent=2) + "\n")
    tasks = [(results, output, config, points, row, seed) for row in selected for seed in config["seeds"]]
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        futures = [executor.submit(record_trial, task) for task in tasks]
        for count, future in enumerate(as_completed(futures), 1):
            filename, reused = future.result()
            print(f"[{count}/{len(tasks)}] {'Reused' if reused else 'Verified'} {filename}", flush=True)
    print(f"Saved densely recorded selected-rate curves to {output.resolve()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--record-points", type=int, default=3000)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    record(args.results, args.record_points, args.jobs, args.resume)
