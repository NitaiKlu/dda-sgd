"""Explicit diagnostic: test static exponential gossip instead of one-peer gossip.

This is a separate experiment, not a modification of the paper preset. The
paper calls its graph one-peer; a commented draft in its source calls it static.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from ..common.topologies import Topology
from .problem import LeastSquares
from .run import Config, record_steps, simulate, write_csv


def trial(task):
    workers, seed, output = task
    config = Config()
    data_seed, noise_seed = np.random.SeedSequence([seed, workers, config.dimension]).spawn(2)
    problem = LeastSquares.sample(workers, config.dimension, 1, np.random.default_rng(data_seed))
    result = simulate(problem, Topology("static_exponential", workers), config.learning_rates, 1, config.iterations,
                      record_steps(config.iterations, config.record_points), np.random.default_rng(noise_seed))
    np.savez_compressed(output / f"m{workers}_seed{seed}.npz", **result)
    return workers, seed, result["error"][:, -1]


def run(output: Path, jobs: int) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty diagnostic output directory")
    output.mkdir(parents=True, exist_ok=True)
    config = Config()
    metadata = {"diagnostic": "static directed exponential", "noise_variance": 1,
                "heterogeneity_variance": 1, "config": asdict(config),
                "scope": "all worker counts and three seeds, sigma^2=zeta^2=1 only",
                "mixing": "equal weights on self and all incoming peers at offsets 1,2,4,...",
                "source_note": "main.tex line 1222 has a commented reference to static exponential gossip; this is a hypothesis"}
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    groups, rows = {}, []
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        futures = [executor.submit(trial, (workers, seed, output))
                   for workers in config.workers for seed in config.seeds]
        for future in as_completed(futures):
            workers, seed, errors = future.result()
            groups.setdefault(workers, []).append((seed, errors))
            if len(groups[workers]) != len(config.seeds):
                continue
            values = np.asarray([errors for _, errors in sorted(groups[workers])])
            means = values.mean(axis=0)
            index = int(np.argmin(means))
            selected = values[:, index]
            rows.append({"workers": workers, "topology": "static_exponential", "noise_variance": 1,
                         "heterogeneity_variance": 1, "learning_rate": config.learning_rates[index],
                         "mean_final_error": means[index], "std_final_error": selected.std(ddof=1)})
            write_csv(output / "summary.csv", sorted(rows, key=lambda row: row["workers"]))
            print(f"Static diagnostic M={workers}: eta={config.learning_rates[index]}, error={means[index]:.6g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.output, args.jobs)
