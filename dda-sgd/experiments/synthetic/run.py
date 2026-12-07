"""Run synthetic DSGD or DAT-SGD: python -m experiments.synthetic.run."""

from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import platform
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from ..common.dsgd import dsgd_step
from ..common.dat_sgd import dat_sgd_step
from ..common.topologies import Topology
from .problem import LeastSquares


@dataclass(frozen=True)
class Config:
    algorithm: str = "dsgd"
    initialization: str = "zeros"
    dimension: int = 50
    iterations: int = 100_000
    workers: tuple[int, ...] = (4, 9, 25, 49, 100)
    topologies: tuple[str, ...] = ("ring", "torus", "exponential")
    noise_variances: tuple[float, ...] = (1.0, 10.0)
    heterogeneity_variances: tuple[float, ...] = (1.0, 10.0)
    learning_rates: tuple[float, ...] = (0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1)
    seeds: tuple[int, ...] = (0, 1, 2)
    record_points: int = 300

    def validate(self) -> None:
        if self.algorithm not in ("dsgd", "dat_sgd"):
            raise ValueError("algorithm must be dsgd or dat_sgd")
        if self.initialization not in ("zeros", "normal", "normal_local"):
            raise ValueError("initialization must be zeros, normal, or normal_local")
        if min(self.dimension, self.iterations, self.record_points) < 1:
            raise ValueError("dimension, iterations, and record_points must be positive")
        for field in ("workers", "topologies", "noise_variances", "heterogeneity_variances",
                      "learning_rates", "seeds"):
            values = getattr(self, field)
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{field} must be nonempty and contain no duplicates")
        if any(seed < 0 for seed in self.seeds):
            raise ValueError("seeds must be nonnegative")
        for field in ("noise_variances", "heterogeneity_variances", "learning_rates"):
            if any(not np.isfinite(v) or v < 0 for v in getattr(self, field)):
                raise ValueError(f"{field} must be finite and nonnegative")
        if min(self.learning_rates) <= 0:
            raise ValueError("learning rates must be positive")
        for workers in self.workers:
            for topology in self.topologies:
                Topology(topology, workers)


def record_steps(iterations: int, points: int) -> np.ndarray:
    """Include initialization and the exact final step, with logarithmic spacing."""
    return np.unique(np.concatenate(([0, iterations],
        np.geomspace(1, iterations, min(points, iterations)).astype(np.int64))))


def simulate(problem: LeastSquares, topology: Topology, learning_rates: tuple[float, ...],
             noise_variance: float, iterations: int, steps: np.ndarray,
             rng: np.random.Generator, *, algorithm: str = "dsgd",
             initial_parameters: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Batch learning-rate trials; use identical gradient noise for each rate.

    DAT-SGD evaluates gradients and error at its averaged query x; DSGD at w.
    No momentum or gradient clipping is applied.
    Trials exceeding 1e100 in parameter magnitude are marked divergent and
    excluded from selection. Other rates continue using the same noise stream.
    """
    workers, dimension = problem.linear.shape
    if algorithm not in ("dsgd", "dat_sgd"):
        raise ValueError("unknown algorithm")
    initial = np.zeros(dimension) if initial_parameters is None else np.asarray(initial_parameters, dtype=float)
    if initial.shape not in ((dimension,), (workers, dimension)) or not np.isfinite(initial).all():
        raise ValueError("initial_parameters must be a finite shared vector or worker matrix")
    parameters = np.broadcast_to(initial, (len(learning_rates), workers, dimension)).copy()
    latent = parameters.copy() if algorithm == "dat_sgd" else None
    rates = np.asarray(learning_rates)[:, None, None]
    active = np.ones(len(learning_rates), dtype=bool)
    diverged_at = np.full(len(learning_rates), -1, dtype=np.int64)
    history = {key: np.empty((len(learning_rates), len(steps)))
               for key in problem.metrics(parameters)}
    cursor = 0

    def record() -> None:
        for key, values in problem.metrics(parameters).items():
            history[key][:, cursor] = np.where(active, values, np.inf)

    record()
    cursor += 1
    noise_scale = np.sqrt(noise_variance / dimension)
    for step in range(iterations):
        if not active.any():
            for values in history.values():
                values[:, cursor:] = np.inf
            break
        noise = rng.normal(size=(workers, dimension)) * noise_scale
        gradients = problem.gradient(parameters) + noise
        with np.errstate(over="ignore", invalid="ignore"):
            if algorithm == "dat_sgd":
                latent, parameters = dat_sgd_step(latent, parameters, gradients, rates, topology.mix, step)
            else:
                parameters = dsgd_step(parameters, gradients, rates, topology.mix, step)
        stable = np.all(np.isfinite(parameters) & (np.abs(parameters) <= 1e100), axis=(-2, -1))
        if latent is not None:
            stable &= np.all(np.isfinite(latent) & (np.abs(latent) <= 1e100), axis=(-2, -1))
        newly_diverged = active & ~stable
        diverged_at[newly_diverged] = step + 1
        active &= stable
        parameters[~active] = 0  # Dummy state; all their reported metrics are +inf.
        if latent is not None:
            latent[~active] = 0
        if cursor < len(steps) and step + 1 == steps[cursor]:
            record()
            cursor += 1
    parameters[~active] = np.nan
    if latent is not None:
        latent[~active] = np.nan
    return dict(history, steps=steps, learning_rates=np.asarray(learning_rates),
                final_parameters=parameters, diverged_at=diverged_at,
                optimum=problem.optimum, reference=problem.reference, initial_parameters=initial,
                **({"final_latent_parameters": latent} if latent is not None else {}))


def stem(workers: int, noise: float, heterogeneity: float, topology: str, seed: int) -> str:
    return f"m{workers}_noise{noise:g}_heterogeneity{heterogeneity:g}_{topology}_seed{seed}"


def write_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _saved_trial(task: tuple) -> dict:
    """Execute or reuse one seed's entire learning-rate batch in a child process."""
    config, output, workers, noise, heterogeneity, topology_name, seed = task
    filename = stem(workers, noise, heterogeneity, topology_name, seed) + ".npz"
    path = output / "trials" / filename
    result = None
    if path.exists():
        try:
            with np.load(path) as saved:
                result = {key: saved[key].copy() for key in saved.files}
        except (OSError, ValueError, EOFError, BadZipFile):
            pass  # An interrupted compressed-file write can be rerun safely.
    if result is None:
        data_seed, noise_seed, initial_seed = np.random.SeedSequence([seed, workers, config.dimension]).spawn(3)
        problem = LeastSquares.sample(workers, config.dimension, heterogeneity, np.random.default_rng(data_seed))
        result = simulate(problem, Topology(topology_name, workers), config.learning_rates, noise,
                          config.iterations, record_steps(config.iterations, config.record_points),
                          np.random.default_rng(noise_seed), algorithm=config.algorithm,
                          initial_parameters=(np.random.default_rng(initial_seed).normal(
                              size=(workers, config.dimension) if config.initialization == "normal_local" else config.dimension)
                              if config.initialization != "zeros" else None))
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **result)
        temporary.replace(path)
    return {"group": (workers, noise, heterogeneity, topology_name), "seed": seed,
            "trial_file": f"trials/{filename}", "diverged_at": result["diverged_at"],
            **{key: result[key][:, -1] for key in ("error", "average_error", "consensus", "excess_loss")}}


def _parallel_run(config: Config, output: Path, jobs: int, resume: bool) -> None:
    config.validate()
    expected_config = json.loads(json.dumps(asdict(config)))
    if resume:
        metadata = json.loads((output / "config.json").read_text())
        original = {"algorithm": "dsgd", "initialization": "zeros", **metadata["config"]}
        if original != expected_config:
            raise ValueError("--resume requires exactly the original experiment configuration")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError(f"Output directory is nonempty: {output}; choose a new --output or --resume")
        output.mkdir(parents=True, exist_ok=True)
        (output / "trials").mkdir()
        metadata = {"config": expected_config, "algorithm": "DAT-SGD" if config.algorithm == "dat_sgd" else "DSGD", "paper": "https://arxiv.org/pdf/2506.00961",
                    "python": platform.python_version(), "numpy": np.__version__, "initialization": config.initialization,
                    "evaluated_state": "x (averaged query)" if config.algorithm == "dat_sgd" else "w",
                    "anytime_weights": "alpha_t = 1" if config.algorithm == "dat_sgd" else None,
                    "variance_convention": "Figure 1 labels: sigma^2, zeta^2",
                    "selection": "minimize mean final error across seeds",
                    "rng": "SeedSequence([seed, workers, dimension]).spawn(3): data, gradient noise, initialization"}
    metadata["jobs"] = jobs
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    tasks = [(config, output, workers, noise, heterogeneity, topology, seed)
             for workers in config.workers for noise in config.noise_variances
             for heterogeneity in config.heterogeneity_variances for topology in config.topologies
             for seed in config.seeds]
    groups, candidates, summaries = {}, [], []
    total = len(tasks) // len(config.seeds)
    started = perf_counter()
    with (ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext()) as executor:
        completed = (future.result() for future in as_completed(
            [executor.submit(_saved_trial, task) for task in tasks])) if executor else map(_saved_trial, tasks)
        for trial in completed:
            group = trial["group"]
            groups.setdefault(group, []).append(trial)
            if len(groups[group]) != len(config.seeds):
                continue
            workers, noise, heterogeneity, topology = group
            seed_trials = sorted(groups[group], key=lambda entry: entry["seed"])
            errors = np.asarray([entry["error"] for entry in seed_trials])
            means = errors.mean(axis=0)
            best = int(np.argmin(means))
            selected = errors[:, best]
            valid = np.isfinite(selected).all()
            for entry in seed_trials:
                for index, rate in enumerate(config.learning_rates):
                    candidates.append({"workers": workers, "topology": topology, "noise_variance": noise,
                        "heterogeneity_variance": heterogeneity, "seed": entry["seed"], "learning_rate": rate,
                        "final_error": entry["error"][index], "final_average_error": entry["average_error"][index],
                        "final_consensus": entry["consensus"][index], "final_excess_loss": entry["excess_loss"][index],
                        "diverged_at": entry["diverged_at"][index], "trial_file": entry["trial_file"]})
            summaries.append({"workers": workers, "topology": topology, "noise_variance": noise,
                "heterogeneity_variance": heterogeneity, "learning_rate": config.learning_rates[best] if valid else "",
                "mean_final_error": means[best],
                "std_final_error": selected.std(ddof=1) if valid and len(selected) > 1 else (0.0 if valid else ""),
                "num_seeds": len(config.seeds), "status": "ok" if valid else "all_rates_diverged"})
            sort_key = lambda row: (row["workers"], row["noise_variance"], row["heterogeneity_variance"], row["topology"])
            write_csv(output / "candidates.csv", sorted(candidates, key=lambda row: (*sort_key(row), row["seed"], row["learning_rate"])))
            write_csv(output / "summary.csv", sorted(summaries, key=sort_key))
            print(f"[{len(summaries)}/{total}] M={workers}, {topology}, noise={noise:g}, heterogeneity={heterogeneity:g}: "
                  f"eta={summaries[-1]['learning_rate']}, error={means[best]:.6g} "
                  f"({perf_counter() - started:.1f}s)", flush=True)
    print(f"Saved results to {output.resolve()}", flush=True)


def run(config: Config, output: Path, jobs: int = 1, resume: bool = False) -> None:
    if jobs < 1:
        raise ValueError("jobs must be positive")
    _parallel_run(config, output, jobs, resume)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("dsgd", "dat_sgd"))
    parser.add_argument("--initialization", choices=("zeros", "normal", "normal_local"))
    parser.add_argument("--preset", choices=("paper", "smoke"), default="paper")
    parser.add_argument("--jobs", type=int, default=1, help="Independent CPU processes (e.g. 4)")
    parser.add_argument("--resume", action="store_true", help="Reuse completed trials with identical configuration")
    parser.add_argument("--output", type=Path, help="Fresh output directory (defaults to results/<preset>)")
    for flag in ("dimension", "iterations", "record-points"):
        parser.add_argument(f"--{flag}", type=int)
    parser.add_argument("--workers", nargs="+", type=int)
    parser.add_argument("--topologies", nargs="+", choices=("ring", "torus", "torus_unique", "exponential", "static_exponential"))
    parser.add_argument("--seeds", nargs="+", type=int)
    for flag in ("noise-variances", "heterogeneity-variances", "learning-rates"):
        parser.add_argument(f"--{flag}", nargs="+", type=float)
    args = parser.parse_args()
    config = Config() if args.preset == "paper" else Config(
        dimension=8, iterations=200, workers=(4, 9), learning_rates=(0.001, 0.01, 0.1), record_points=40)
    overrides = {field: tuple(value) if isinstance(value, list) else value
                 for field in asdict(config) if (value := getattr(args, field)) is not None}
    config = replace(config, **overrides)
    try:
        run(config, args.output or Path(__file__).parent / "results" / (args.preset if config.algorithm == "dsgd" else args.preset + "_dat_sgd"),
            jobs=args.jobs, resume=args.resume)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
