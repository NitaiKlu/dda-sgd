"""Check one-peer clock-phase sensitivity by continuing saved DSGD states for one cycle."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..common.dsgd import dsgd_step
from ..common.topologies import Topology
from .problem import LeastSquares
from .run import stem, write_csv


def check(results: Path, reference: Path, output: Path):
    config = json.loads((results / "config.json").read_text())["config"]
    if config.get("algorithm", "dsgd") != "dsgd":
        raise ValueError("This clock-phase check requires DSGD states")
    with (reference / "figure1_dsgd.csv").open() as handle:
        published = {int(row["workers"]): float(row["paper_error"]) for row in csv.DictReader(handle)
                     if row["topology"] == "exponential" and float(row["noise_variance"]) == 1
                     and float(row["heterogeneity_variance"]) == 1}
    with (results / "summary.csv").open() as handle:
        selected = [row for row in csv.DictReader(handle) if row["topology"] == "exponential"
                    and float(row["noise_variance"]) == 1 and float(row["heterogeneity_variance"]) == 1]
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a fresh phase-diagnostic output directory")
    output.mkdir(parents=True, exist_ok=True)
    rows, summaries = [], []
    for row in selected:
        workers, rate = int(row["workers"]), float(row["learning_rate"])
        topology = Topology("exponential", workers)
        curves = []
        for seed in config["seeds"]:
            data_seed = np.random.SeedSequence([seed, workers, config["dimension"]]).spawn(2)[0]
            problem = LeastSquares.sample(workers, config["dimension"], 1, np.random.default_rng(data_seed))
            with np.load(results / "trials" / (stem(workers, 1, 1, "exponential", seed) + ".npz")) as saved:
                index = int(np.flatnonzero(saved["learning_rates"] == rate)[0])
                parameters = saved["final_parameters"][index].copy()
                np.testing.assert_allclose(saved["optimum"], problem.optimum, atol=1e-13)
            errors = [float(problem.metrics(parameters)["error"])]
            for extra in range(topology.period):
                step = config["iterations"] + extra
                parameters = dsgd_step(parameters, problem.gradient(parameters), rate, topology.mix, step)
                errors.append(float(problem.metrics(parameters)["error"]))
            curves.append(errors)
        means = np.mean(curves, axis=0)
        for extra, error in enumerate(means):
            rows.append({"workers": workers, "extra_updates": extra,
                         "phase_of_last_update": (config["iterations"] - 1 + extra) % topology.period,
                         "mean_error": error, "paper_error": published[workers],
                         "ratio": error / published[workers]})
        summaries.append({"workers": workers, "period": topology.period, "original_ratio": means[0] / published[workers],
                          "minimum_ratio_over_tail": means.min() / published[workers],
                          "maximum_ratio_over_tail": means.max() / published[workers]})
    write_csv(output / "phases.csv", rows)
    write_csv(output / "summary.csv", summaries)
    (output / "config.json").write_text(json.dumps({"source": str(results), "source_config": config,
        "scope": "sigma^2=zeta^2=1; all worker counts and source seeds",
        "protocol": "continue each saved final state for one complete one-peer cycle; exact gradients with zero added noise in this short tail",
        "limitation": "The tail is a clock-phase diagnostic, not a replacement for the stochastic baseline or a new rate search"}, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.results, args.reference, args.output)
