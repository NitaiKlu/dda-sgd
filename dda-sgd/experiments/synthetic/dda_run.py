"""Fixed-momentum DDA-SGD, with a charged terminal gossip/minibatch block."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
import shutil
from time import perf_counter

import numpy as np

from ..common.dda_sgd import (accelerated_gossip_step, dda_sgd_update,
                              paper_gossip_momentum, paper_optimization_schedule)
from ..common.provenance import manuscript_path
from ..common.topologies import Topology
from .problem import LeastSquares
from .run import Config, record_steps, stem, write_csv


@lru_cache(maxsize=16)
def gossip_polynomials(topology, b, momentum, stepsize):
    """Exact static-block operators for a faster numerical simulator.

    This caches the prescribed B neighbor recurrences, not extra communication.
    The algorithm still spends B micro-rounds; applying the cached operator is
    only an offline simulation optimization for a fixed symmetric topology.
    """
    operators = np.empty((b + 1, topology.workers, topology.workers))
    operators[0] = np.eye(topology.workers)
    previous = operators[0]
    for s in range(b):
        operators[s + 1] = accelerated_gossip_step(operators[s], previous, topology.mix, s,
                                                  momentum=momentum, stepsize=stepsize)
        previous = operators[s]
    return operators


@dataclass(frozen=True)
class DDAConfig(Config):
    algorithm: str = "dda_sgd"
    initialization: str = "normal"
    topologies: tuple[str, ...] = ("ring", "torus_unique")
    block_lengths: tuple[int, ...] = (1, 4, 16, 100, 500)
    optimization_momentum: float = .9
    gossip_momentum: float = .9
    gossip_stepsize: float = .5
    momentum_schedule: str = "constant"

    def validate(self) -> None:
        Config(**{key: value for key, value in asdict(self).items()
                  if key in Config.__dataclass_fields__ and key != "algorithm"}, algorithm="dsgd").validate()
        if self.algorithm != "dda_sgd" or self.initialization == "normal_local":
            raise ValueError("DDA-SGD requires algorithm dda_sgd and common initialization")
        if any(name not in ("ring", "torus", "torus_unique", "exponential") for name in self.topologies):
            raise ValueError("DDA-SGD topologies are ring, torus, or one-peer exponential")
        if not self.block_lengths or len(set(self.block_lengths)) != len(self.block_lengths):
            raise ValueError("block_lengths must be nonempty and unique")
        if any(b < 1 or self.iterations % b or self.iterations // b < 2 for b in self.block_lengths):
            raise ValueError("each B must divide the budget and leave at least one update plus a terminal block")
        if not 0 <= self.optimization_momentum < 1 or not 0 <= self.gossip_momentum < 1:
            raise ValueError("momenta must lie in [0, 1)")
        if self.momentum_schedule not in ("constant", "paper"):
            raise ValueError("momentum_schedule must be constant or paper")
        if not 0 < self.gossip_stepsize <= .5:
            raise ValueError("gossip_stepsize must lie in (0, .5] for this symmetric-graph experiment")


def simulate_dda(problem: LeastSquares, topology: Topology, learning_rates: tuple[float, ...],
                 noise_variance: float, iterations: int, steps: np.ndarray,
                 rng: np.random.Generator, *, block_length: int,
                 initial_parameters: np.ndarray, optimization_momentum: float = .9,
                 gossip_momentum: float = .9, gossip_stepsize: float = .5,
                 gossip_backend: str = "explicit", momentum_schedule: str = "constant") -> dict:
    """Run Algorithm 1's t=0,...,T loop in exactly `iterations` micro-rounds.

    T=iterations/B-1. In the final block eta_T=theta_T=0; its B gradient
    samples and B communication rounds are charged, although these samples
    do not update the returned mixed primal. Noise is sampled per micro-round,
    not synthesized with a different minibatch RNG. Across B and rates the
    underlying noise stream is identical. Recorded states are the current
    gossip copies Y^(s), with final output X_tilde_T.
    """
    DDAConfig(dimension=problem.linear.shape[1], iterations=iterations,
              workers=(topology.workers,), topologies=(topology.name,),
              learning_rates=learning_rates, block_lengths=(block_length,),
              optimization_momentum=optimization_momentum, gossip_momentum=gossip_momentum,
              gossip_stepsize=gossip_stepsize, momentum_schedule=momentum_schedule).validate()
    if gossip_backend not in ("explicit", "polynomial"):
        raise ValueError("unknown gossip simulation backend")
    if gossip_backend == "polynomial" and topology.name == "exponential":
        raise ValueError("one-peer exponential gossip changes with the round; use the explicit backend")
    if not np.isfinite(noise_variance) or noise_variance < 0:
        raise ValueError("noise_variance must be finite and nonnegative")
    steps = np.asarray(steps)
    if steps.ndim != 1 or steps[0] != 0 or steps[-1] != iterations or np.any(np.diff(steps) <= 0):
        raise ValueError("steps must increase from zero to the exact final budget")
    workers, dimension = problem.linear.shape
    initial = np.asarray(initial_parameters, dtype=float)
    if initial.shape != (dimension,) or not np.isfinite(initial).all():
        raise ValueError("DDA-SGD requires one finite common initial vector")
    primal = np.broadcast_to(initial, (len(learning_rates), workers, dimension)).copy()
    dual, query, previous_mixed = primal.copy(), primal.copy(), primal.copy()
    if momentum_schedule == "paper":
        gossip_momentum = paper_gossip_momentum(topology.spectral_gap())
    theta = 1 - optimization_momentum
    rate_scale = np.asarray(learning_rates)[:, None, None]
    dual_rates = rate_scale / theta
    active = np.ones(len(learning_rates), dtype=bool)
    diverged_at = np.full(len(learning_rates), -1, dtype=np.int64)
    history = {key: np.empty((len(learning_rates), len(steps))) for key in problem.metrics(primal)}
    cursor = 0

    def record(state):
        nonlocal cursor
        for key, values in problem.metrics(state).items():
            history[key][:, cursor] = np.where(active, values, np.inf)
        cursor += 1

    def check(*states, micro_step):
        nonlocal active
        stable = np.ones_like(active)
        for state in states:
            stable &= np.all(np.isfinite(state) & (np.abs(state) <= 1e100), axis=(-2, -1))
        diverged_at[active & ~stable] = micro_step
        active &= stable
        for state in states:
            state[~active] = 0

    record(primal)
    blocks = iterations // block_length
    mixed = primal.copy()
    operators = (gossip_polynomials(topology, block_length, gossip_momentum, gossip_stepsize)
                 if gossip_backend == "polynomial" and block_length >= 16 else None)
    for t in range(blocks):
        if not active.any():
            for values in history.values():
                values[:, cursor:] = np.inf
            break
        # Draw every worker's every micro-round sample in chronological order.
        noise = rng.normal(size=(block_length, workers, dimension)).mean(axis=0) * np.sqrt(noise_variance / dimension)
        gradients = problem.gradient(query) + noise
        current, previous = primal.copy(), primal.copy()
        with np.errstate(over="ignore", invalid="ignore"):
            # For safely bounded states, the cached operators supply precisely
            # the recorded stages and block endpoint. Near the divergence
            # threshold, retain every explicit stage and its exact stop round.
            safe_bound = 1e100 / np.sqrt(workers * dimension)
            if operators is not None and np.max(np.abs(primal)) < safe_bound:
                base = t * block_length
                end = base + block_length
                mean = primal.mean(axis=-2, keepdims=True)
                disagreement = primal - mean
                stages = [int(step - base) for step in steps[cursor:] if step <= end]
                if not stages or stages[-1] != block_length:
                    stages.append(block_length)
                for s in stages:
                    # Preserve the consensus eigenmode explicitly rather than
                    # allowing row-sum roundoff to accumulate in long blocks.
                    current = mean + operators[s] @ disagreement
                    check(current, micro_step=base + s)
                    if cursor < len(steps) and steps[cursor] == base + s:
                        record(current)
            else:
                for s in range(block_length):
                    micro = t * block_length + s
                    following = accelerated_gossip_step(current, previous, topology.mix, micro,
                                                         momentum=gossip_momentum, stepsize=gossip_stepsize)
                    previous, current = current, following
                    check(current, previous, micro_step=micro + 1)
                    if cursor < len(steps) and steps[cursor] == micro + 1:
                        record(current)
            mixed = current
            if t < blocks - 1:
                if momentum_schedule == "paper":
                    theta_t, query_momentum, next_momentum = paper_optimization_schedule(t)
                    # The searched eta remains the effective primal step: θ_t η_dual,t = eta.
                    step_rates = rate_scale * (t + 2) / 2
                else:
                    theta_t, query_momentum = theta, 0 if t == 0 else optimization_momentum
                    next_momentum, step_rates = optimization_momentum, dual_rates
                primal, dual, query = dda_sgd_update(
                    primal, dual, mixed, previous_mixed, gradients, step_rates,
                    averaging_weight=theta_t, query_momentum=query_momentum,
                    next_query_momentum=next_momentum)
                previous_mixed = mixed.copy()
                check(primal, dual, query, previous_mixed, micro_step=(t + 1) * block_length)
        # An update may fail exactly at a recorded block boundary.
        if cursor and steps[cursor - 1] == (t + 1) * block_length:
            for values in history.values():
                values[~active, cursor - 1] = np.inf
    for state in (mixed, primal, dual, query):
        state[~active] = np.nan
    return dict(history, steps=steps, learning_rates=np.asarray(learning_rates),
                final_parameters=mixed, final_primal_parameters=primal,
                final_dual_parameters=dual, final_query_parameters=query,
                diverged_at=diverged_at, optimum=problem.optimum, reference=problem.reference,
                initial_parameters=initial, block_length=np.asarray(block_length),
                gradient_samples_per_worker=np.asarray(iterations),
                used_gradient_samples_per_worker=np.asarray(iterations - block_length),
                communication_rounds=np.asarray(iterations), update_blocks=np.asarray(blocks - 1),
                gossip_backend=np.asarray(gossip_backend),
                momentum_schedule=np.asarray(momentum_schedule),
                gossip_momentum_used=np.asarray(gossip_momentum),
                spectral_gap=np.asarray(topology.spectral_gap()))


def trial_path(output, workers, noise, heterogeneity, topology, seed, b):
    return output / "trials" / (stem(workers, noise, heterogeneity, topology, seed) + f"_b{b}.npz")


def saved_trial(task):
    config, output, workers, noise, heterogeneity, name, seed, b, backend = task
    path = trial_path(output, workers, noise, heterogeneity, name, seed, b)
    if path.exists():
        with np.load(path) as saved:
            result = {key: saved[key].copy() for key in saved.files}
    else:
        data_seed, noise_seed, initial_seed = np.random.SeedSequence([seed, workers, config.dimension]).spawn(3)
        problem = LeastSquares.sample(workers, config.dimension, heterogeneity, np.random.default_rng(data_seed))
        initial = np.random.default_rng(initial_seed).normal(size=config.dimension) if config.initialization == "normal" else np.zeros(config.dimension)
        result = simulate_dda(problem, Topology(name, workers), config.learning_rates,
                              noise, config.iterations, record_steps(config.iterations, config.record_points),
                              np.random.default_rng(noise_seed), block_length=b, initial_parameters=initial,
                              optimization_momentum=config.optimization_momentum,
                              gossip_momentum=config.gossip_momentum, gossip_stepsize=config.gossip_stepsize,
                              gossip_backend=backend, momentum_schedule=config.momentum_schedule)
        temporary = path.with_suffix(".tmp.npz")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **result)
        temporary.replace(path)
    return {"group": (workers, name, noise, heterogeneity), "seed": seed, "block_length": b,
            "trial_file": str(path.relative_to(output)), "diverged_at": result["diverged_at"],
            **{key: result[key][:, -1] for key in ("error", "average_error", "consensus", "excess_loss")}}


def run(config: DDAConfig, output: Path, jobs: int = 1, resume: bool = False,
        gossip_backend: str = "explicit", reuse_runs=()):
    config.validate()
    if gossip_backend not in ("explicit", "polynomial"):
        raise ValueError("unknown gossip simulation backend")
    if gossip_backend == "polynomial" and "exponential" in config.topologies:
        raise ValueError("one-peer exponential gossip changes with the round; use the explicit backend")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    expected = json.loads(json.dumps(asdict(config)))
    if resume:
        metadata = json.loads((output / "config.json").read_text())
        saved_config = dict(metadata["config"])
        saved_config.setdefault("momentum_schedule", "constant")
        if expected != saved_config:
            raise ValueError("resume requires exactly the original configuration")
        if metadata.get("gossip_backend", "explicit") != gossip_backend:
            raise ValueError("resume requires the original gossip simulation backend")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("output directory is nonempty; use a fresh output or --resume")
        (output / "trials").mkdir(parents=True)
        try:
            manuscript = manuscript_path(__file__)
        except FileNotFoundError:
            manuscript = None
        experiment_root = Path(__file__).resolve().parents[1]
        code_sha256 = {
            str(path.relative_to(experiment_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for folder in (experiment_root / "common", Path(__file__).resolve().parent)
            for path in sorted(folder.glob("*.py"))
        }
        paper = config.momentum_schedule == "paper"
        metadata = {"config": expected, "algorithm": "DDA-SGD (theorem momenta)" if paper else "DDA-SGD (fixed momentum)",
                    "source": "body.tex Algorithm 1",
                    "source_available": manuscript is not None,
                    "source_sha256": hashlib.sha256(manuscript.read_bytes()).hexdigest() if manuscript else None,
                    "code_sha256": code_sha256,
                    "variant": ("theorem momenta β_g(ρ) and m_t=(t-1)/(t+2); step scale is still tuned"
                                if paper else "practical constant momentum, not the theorem parameter schedule"),
                    "theta": "2/(t+2)" if paper else 1 - config.optimization_momentum,
                    "learning_rate": ("effective primal step; dual eta_t = learning_rate / theta_t"
                                      if paper else "effective primal step; dual eta = learning_rate / theta"),
                    "output": "mixed primal X_tilde_T, not the delayed query or temporal average",
                    "budget": "iterations micro-rounds including B charged terminal samples; iterations/B-1 primal updates",
                    "selection": "minimize mean final local error across seeds jointly over B and learning rate",
                    "rng": "SeedSequence([seed, workers, dimension]).spawn(3): data, noise, initialization; chronological noise per micro-round",
                    "python": platform.python_version(), "numpy": np.__version__}
        if paper:
            metadata["spectral_gaps"] = {
                f"{name}-M{workers}": {"rho": gap, "gossip_momentum": paper_gossip_momentum(gap)}
                for name in config.topologies for workers in config.workers
                for gap in (Topology(name, workers).spectral_gap(),)}
    metadata["gossip_backend"] = gossip_backend
    reused = metadata.setdefault("reused_trials", {})
    for donor in reuse_runs:
        donor = Path(donor)
        donor_config = json.loads((donor / "config.json").read_text())["config"]
        # Reuse only precisely paired trials. Graph/worker/variance/seed subsets
        # may differ; all numerical and recording settings must match.
        subsets = {"workers", "topologies", "noise_variances", "heterogeneity_variances", "seeds", "block_lengths"}
        donor_config.setdefault("momentum_schedule", "constant")
        if any(donor_config.get(key) != value for key, value in expected.items() if key not in subsets):
            raise ValueError(f"reuse source has incompatible numerical settings: {donor}")
        for m in set(config.workers) & set(donor_config["workers"]):
            for name in set(config.topologies) & set(donor_config["topologies"]):
                for n in set(config.noise_variances) & set(donor_config["noise_variances"]):
                    for h in set(config.heterogeneity_variances) & set(donor_config["heterogeneity_variances"]):
                        for seed in set(config.seeds) & set(donor_config["seeds"]):
                            for b in set(config.block_lengths) & set(donor_config["block_lengths"]):
                                source = trial_path(donor, m, n, h, name, seed, b)
                                target = trial_path(output, m, n, h, name, seed, b)
                                if source.exists() and not target.exists():
                                    shutil.copy2(source, target)
                                    reused[str(target.relative_to(output))] = {
                                        "source": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    metadata["jobs"] = jobs
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    tasks = [(config, output, m, n, h, name, seed, b, gossip_backend)
             for m in config.workers for n in config.noise_variances for h in config.heterogeneity_variances
             for name in config.topologies for b in config.block_lengths for seed in config.seeds]
    groups, candidates, summaries = {}, [], []
    total = len(tasks) // (len(config.seeds) * len(config.block_lengths))
    started = perf_counter()
    with (ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext()) as executor:
        trials = (future.result() for future in as_completed([executor.submit(saved_trial, task) for task in tasks])) if executor else map(saved_trial, tasks)
        for trial in trials:
            group = trial["group"]
            groups.setdefault(group, []).append(trial)
            if len(groups[group]) != len(config.seeds) * len(config.block_lengths):
                continue
            m, name, n, h = group
            by_b = []
            for b in config.block_lengths:
                entries = sorted((row for row in groups[group] if row["block_length"] == b), key=lambda row: row["seed"])
                errors = np.asarray([entry["error"] for entry in entries])
                for entry in entries:
                    for i, rate in enumerate(config.learning_rates):
                        candidates.append({"workers": m, "topology": name, "noise_variance": n,
                            "heterogeneity_variance": h, "seed": entry["seed"], "block_length": b,
                            "learning_rate": rate, "final_error": entry["error"][i],
                            "final_average_error": entry["average_error"][i],
                            "final_consensus": entry["consensus"][i], "final_excess_loss": entry["excess_loss"][i],
                            "diverged_at": entry["diverged_at"][i], "trial_file": entry["trial_file"]})
                best = int(np.argmin(errors.mean(axis=0)))
                by_b.append((errors[:, best].mean(), b, best, errors[:, best]))
            mean, b, best, errors = min(by_b, key=lambda item: item[0])
            valid = np.isfinite(mean)
            summaries.append({"workers": m, "topology": name, "noise_variance": n,
                "heterogeneity_variance": h, "block_length": b if valid else "",
                "learning_rate": config.learning_rates[best] if valid else "", "mean_final_error": mean,
                "std_final_error": errors.std(ddof=1) if valid and len(errors) > 1 else 0,
                "num_seeds": len(errors), "status": "ok" if valid else "all_rates_diverged"})
            key = lambda row: (row["workers"], row["topology"], row["noise_variance"], row["heterogeneity_variance"])
            write_csv(output / "candidates.csv", sorted(candidates, key=lambda row: (*key(row), row["block_length"], row["seed"], row["learning_rate"])))
            write_csv(output / "summary.csv", sorted(summaries, key=key))
            print(f"[{len(summaries)}/{total}] M={m} {name} noise={n:g} heterogeneity={h:g}: "
                  f"B={b}, eta={config.learning_rates[best]:g}, error={mean:.6g} ({perf_counter()-started:.1f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gossip-backend", choices=("explicit", "polynomial"), default="explicit",
                        help="Polynomial caches the same fixed-graph recurrence for offline simulation")
    parser.add_argument("--reuse-run", type=Path, action="append", default=[],
                        help="Reuse precisely matching completed seed/B grids; may be repeated")
    for name in ("dimension", "iterations", "record_points"):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("optimization_momentum", "gossip_momentum", "gossip_stepsize"):
        parser.add_argument("--" + name.replace("_", "-"), type=float)
    for name in ("workers", "seeds", "block_lengths"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, nargs="+")
    for name in ("noise_variances", "heterogeneity_variances", "learning_rates"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, nargs="+")
    parser.add_argument("--topologies", nargs="+", choices=("ring", "torus", "torus_unique", "exponential"))
    parser.add_argument("--initialization", choices=("zeros", "normal"))
    parser.add_argument("--momentum-schedule", choices=("constant", "paper"),
                        help="paper uses Theorem 1's β_g(ρ), θ_t and m_t; eta stays the tuned primal step")
    args = parser.parse_args()
    overrides = {key: tuple(value) if isinstance(value, list) else value for key in asdict(DDAConfig())
                 if (value := getattr(args, key, None)) is not None}
    try:
        run(replace(DDAConfig(), **overrides), args.output, args.jobs, args.resume,
            args.gossip_backend, args.reuse_run)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
