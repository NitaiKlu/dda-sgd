"""Solve DSGD's deterministic periodic limit to distinguish graph hypotheses.

These are noiseless limiting biases, not replacement stochastic experiments.
The published local-error metric is kept throughout. Requires SciPy.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from ..common.topologies import Topology
from .problem import LeastSquares
from .run import stem, write_csv


@dataclass(frozen=True)
class GraphHypothesis:
    name: str
    workers: int

    @property
    def period(self):
        if self.name in ("one_peer", "one_peer_bidirectional"):
            return max(1, (self.workers - 1).bit_length())
        if self.name == "one_peer_floor":
            return max(1, self.workers.bit_length() - 1)
        return 1

    def mix(self, values, step):
        if self.name == "static_directed":
            return Topology("static_exponential", self.workers).mix(values, step)
        if self.name == "static_symmetric":
            offsets = {0}
            for exponent in range((self.workers - 1).bit_length()):
                offset = 1 << exponent
                offsets.update((offset % self.workers, -offset % self.workers))
            return sum(np.roll(values, offset, axis=-2) for offset in sorted(offsets)) / len(offsets)
        if self.name == "cycle_gossip":
            topology = Topology("exponential", self.workers)
            for phase in range(topology.period):
                values = topology.mix(values, phase)
            return values
        offset = 1 << (step % self.period)
        if self.name == "one_peer_bidirectional":
            return (values + np.roll(values, offset, axis=-2) + np.roll(values, -offset, axis=-2)) / 3
        if self.name not in ("one_peer", "one_peer_floor"):
            raise ValueError(f"Unknown graph hypothesis: {self.name}")
        return (values + np.roll(values, offset, axis=-2)) / 2


def stationary_cycle(problem, graph, rate):
    """Return errors relative to x*, before each phase of a stationary cycle."""
    shape = problem.linear.shape
    drift = problem.gradient(np.broadcast_to(problem.optimum, shape))

    def advance(error, phase, include_drift):
        gradient = (problem.hessians @ error[..., None])[..., 0]
        if include_drift:
            gradient = gradient + drift
        return graph.mix(error - rate * gradient, phase)

    def cycle(error, include_drift):
        for phase in range(graph.period):
            error = advance(error, phase, include_drift)
        return error

    forcing = cycle(np.zeros(shape), True)
    operator = LinearOperator((np.prod(shape), np.prod(shape)), dtype=np.float64,
                              matvec=lambda v: (v.reshape(shape) - cycle(v.reshape(shape), False)).ravel())
    solution, info = gmres(operator, forcing.ravel(), rtol=1e-11, atol=1e-14, restart=100, maxiter=100)
    if info != 0:
        raise RuntimeError(f"Stationary solve failed: {graph}, status={info}")
    error = solution.reshape(shape)
    residual = float(np.linalg.norm(cycle(error, True) - error))
    if residual > 1e-10 * max(1, np.linalg.norm(error)):
        raise RuntimeError(f"Large periodic fixed-point residual: {residual}")
    phases = []
    for phase in range(graph.period):
        phases.append(error.copy())
        error = advance(error, phase, True)
    return np.stack(phases), residual


def investigate(source, reference, output):
    from .compare_algorithms import read_rows
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh diagnostic output directory")
    config = json.loads((source / "config.json").read_text())["config"]
    if config.get("algorithm", "dsgd") != "dsgd":
        raise ValueError("Stationary graph diagnostic requires DSGD source trials")
    published = {int(row["workers"]): float(row["paper_error"])
                 for row in read_rows(reference / "figure1_dsgd.csv")
                 if row["topology"] == "exponential" and float(row["noise_variance"]) == float(row["heterogeneity_variance"]) == 1}
    output.mkdir(parents=True, exist_ok=True)
    hypotheses = ("one_peer", "one_peer_floor", "one_peer_bidirectional", "static_directed", "static_symmetric", "cycle_gossip")
    rows, arrays = [], {}
    for workers in config["workers"]:
        for seed in config["seeds"]:
            data_seed = np.random.SeedSequence([seed, workers, config["dimension"]]).spawn(3)[0]
            problem = LeastSquares.sample(workers, config["dimension"], 1, np.random.default_rng(data_seed))
            with np.load(source / "trials" / (stem(workers, 1, 1, "exponential", seed) + ".npz")) as original:
                np.testing.assert_array_equal(problem.optimum, original["optimum"])
            for hypothesis in hypotheses:
                graph = GraphHypothesis(hypothesis, workers)
                phases, residual = stationary_cycle(problem, graph, .0001)
                local_errors = np.mean(np.sum(phases ** 2, axis=-1), axis=-1)
                phase = config["iterations"] % graph.period
                average = phases.mean(axis=0)
                arrays[f"m{workers}_{hypothesis}_seed{seed}"] = phases
                rows.append({"workers": workers, "seed": seed, "hypothesis": hypothesis,
                             "period": graph.period, "endpoint_phase": phase, "learning_rate": .0001,
                             "bias_at_endpoint_phase": float(local_errors[phase]),
                             "minimum_phase_bias": float(local_errors.min()), "maximum_phase_bias": float(local_errors.max()),
                             "cycle_average_bias": float(np.mean(np.sum(average ** 2, axis=-1))),
                             "network_average_bias": float(np.sum(phases[phase].mean(axis=0) ** 2)),
                             "cycle_residual": residual, "paper_error": published[workers]})
        print(f"Solved all graph hypotheses for M={workers}", flush=True)
    summary = []
    for workers in config["workers"]:
        for hypothesis in hypotheses:
            selected = [row for row in rows if row["workers"] == workers and row["hypothesis"] == hypothesis]
            summary.append({"workers": workers, "hypothesis": hypothesis,
                            **{metric: float(np.mean([row[metric] for row in selected]))
                               for metric in ("bias_at_endpoint_phase", "minimum_phase_bias", "maximum_phase_bias",
                                              "cycle_average_bias", "network_average_bias")},
                            "paper_error": published[workers],
                            "endpoint_bias_over_paper": float(np.mean([row["bias_at_endpoint_phase"] for row in selected])) / published[workers]})
    write_csv(output / "seed_biases.csv", rows)
    write_csv(output / "summary.csv", summary)
    np.savez_compressed(output / "stationary_cycles.npz", **arrays)
    (output / "config.json").write_text(json.dumps({"source": str(source.resolve()), "dimension": config["dimension"],
        "workers": config["workers"], "seeds": config["seeds"], "heterogeneity_variance": 1,
        "noise_variance": 0, "learning_rate": .0001, "hypotheses": hypotheses,
        "note": "Noiseless periodic limiting biases; cycle_gossip uses ceil(log2 M) communication rounds per gradient."}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    investigate(args.source, args.reference, args.output)
