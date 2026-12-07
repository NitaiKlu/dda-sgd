"""Fresh-seed evaluation with all hyperparameters frozen from training runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from ..common.topologies import Topology
from .dda_run import simulate_dda
from .problem import LeastSquares
from .run import record_steps, simulate, stem, write_csv


def key(row):
    return int(row["workers"]), row["topology"], float(row["noise_variance"]), float(row["heterogeneity_variance"])


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def evaluate(task):
    config, group, seed, selected, output = task
    m, name, n, h = group
    data_seed, noise_seed, initial_seed = np.random.SeedSequence([seed, m, config["dimension"]]).spawn(3)
    problem = LeastSquares.sample(m, config["dimension"], h, np.random.default_rng(data_seed))
    initial = (np.random.default_rng(initial_seed).normal(size=config["dimension"])
               if config["initialization"] == "normal" else np.zeros(config["dimension"]))
    topology = Topology(name, m)
    steps = record_steps(config["iterations"], 300)
    rows = []
    for algorithm in ("dsgd", "dat_sgd", "dda_sgd"):
        row = selected[algorithm]
        path = output / "trials" / (algorithm + "_" + stem(m, n, h, name, seed) + ".npz")
        if path.exists():
            with np.load(path) as saved:
                result = {key: saved[key].copy() for key in saved.files}
        elif algorithm == "dda_sgd":
            result = simulate_dda(problem, topology, (float(row["learning_rate"]),), n,
                config["iterations"], steps, np.random.default_rng(noise_seed),
                block_length=int(row["block_length"]), initial_parameters=initial,
                optimization_momentum=config["optimization_momentum"],
                gossip_momentum=config["gossip_momentum"], gossip_stepsize=config["gossip_stepsize"],
                gossip_backend="polynomial")
        else:
            result = simulate(problem, topology, (float(row["learning_rate"]),), n,
                config["iterations"], steps, np.random.default_rng(noise_seed),
                algorithm=algorithm, initial_parameters=initial)
        if not path.exists():
            temporary = path.with_suffix(".tmp.npz")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, **result)
            temporary.replace(path)
        np.testing.assert_array_equal(result["optimum"], problem.optimum)
        np.testing.assert_array_equal(result["initial_parameters"], initial)
        np.testing.assert_array_equal(result["learning_rates"], [float(row["learning_rate"])])
        if algorithm == "dda_sgd" and int(result["block_length"]) != int(row["block_length"]):
            raise ValueError("cached held-out trial has different frozen B")
        if result["steps"][-1] != config["iterations"] or result["diverged_at"][0] != -1:
            raise ValueError("selected held-out trial did not complete its budget")
        expected = np.mean(np.sum((result["final_parameters"][0] - problem.optimum) ** 2, axis=-1))
        np.testing.assert_allclose(result["error"][0, -1], expected, rtol=1e-12)
        rows.append({"workers": m, "topology": name, "noise_variance": n, "heterogeneity_variance": h,
            "seed": seed, "algorithm": algorithm, "learning_rate": float(row["learning_rate"]),
            "block_length": int(row["block_length"]) if algorithm == "dda_sgd" else 1,
            "final_error": float(expected), "trial_file": str(path.relative_to(output))})
    return rows


def validate(dda, dsgd, dat, output, seeds=(3, 4, 5, 6, 7), workers=(9, 25, 100), jobs=4, reuse_run=None):
    config = json.loads((dda / "config.json").read_text())["config"]
    if not seeds or jobs < 1 or set(seeds) & set(config["seeds"]) or len(set(seeds)) != len(seeds):
        raise ValueError("held-out seeds must be unique and disjoint from tuning seeds")
    for path in (dsgd, dat):
        other = json.loads((path / "config.json").read_text())["config"]
        for field in ("dimension", "iterations", "initialization", "seeds", "learning_rates"):
            if other[field] != config[field]:
                raise ValueError("held-out selections come from unpaired tuning experiments")
    selections = {name: {key(row): row for row in read_rows(path / "summary.csv")}
                  for name, path in (("dda_sgd", dda), ("dsgd", dsgd), ("dat_sgd", dat))}
    groups = [(m, name, 1., 1.) for m in workers for name in config["topologies"]]
    frozen = {name: [{"group": group, "learning_rate": float(rows[group]["learning_rate"]),
                     "block_length": int(rows[group]["block_length"]) if name == "dda_sgd" else 1}
                    for group in groups] for name, rows in selections.items()}
    metadata = {"source_config": config, "evaluation_seeds": list(seeds), "groups": groups,
                "protocol": "all parameters frozen before evaluating fresh data, initialization and noise seeds",
                "simulation": "explicit gossip recurrence or numerically verified cached static polynomials; backend recorded in new NPZ files",
                "frozen_parameters": frozen,
                "selection_sha256": hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()}
    metadata = json.loads(json.dumps(metadata))
    if (output / "config.json").exists():
        if json.loads((output / "config.json").read_text()) != metadata:
            raise ValueError("existing held-out evaluation uses different selections or settings")
    else:
        (output / "trials").mkdir(parents=True)
        (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    donors = [] if reuse_run is None else ([reuse_run] if isinstance(reuse_run, Path) else reuse_run)
    for donor_path in donors:
        donor = json.loads((donor_path / "config.json").read_text())
        for field in ("dimension", "iterations", "initialization"):
            if donor["source_config"][field] != config[field]:
                raise ValueError("cached validation run uses different data or budget")
        for name, parameters in donor["frozen_parameters"].items():
            for row in parameters:
                # Different tuning grids are harmless; only exactly matching
                # frozen parameters can reuse a completed evaluation trial.
                if row not in metadata["frozen_parameters"][name]:
                    continue
                if name == "dda_sgd" and any(donor["source_config"][field] != config[field]
                       for field in ("optimization_momentum", "gossip_momentum", "gossip_stepsize")):
                    continue
                m, topology, n, h = row["group"]
                for seed in set(seeds) & set(donor["evaluation_seeds"]):
                    filename = name + "_" + stem(m, n, h, topology, seed) + ".npz"
                    path, destination = donor_path / "trials" / filename, output / "trials" / filename
                    if path.exists() and not destination.exists():
                        temporary = destination.with_suffix(".tmp.npz")
                        shutil.copyfile(path, temporary)
                        temporary.replace(destination)
    tasks = [(config, group, seed, {name: rows[group] for name, rows in selections.items()}, output)
             for group in groups for seed in seeds]
    all_rows = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        for i, future in enumerate(as_completed([executor.submit(evaluate, task) for task in tasks]), 1):
            all_rows.extend(future.result())
            write_csv(output / "candidates.csv", sorted(all_rows, key=lambda row: (*key(row), row["seed"], row["algorithm"])))
            print(f"Held-out paired seed groups: {i}/{len(tasks)} ({perf_counter()-started:.1f}s)", flush=True)
    summaries = []
    for group in groups:
        rows = [row for row in all_rows if key(row) == group]
        errors = {name: np.asarray([next(row["final_error"] for row in rows if row["algorithm"] == name and row["seed"] == seed)
                                   for seed in seeds]) for name in selections}
        summaries.append({"workers": group[0], "topology": group[1], "noise_variance": 1., "heterogeneity_variance": 1.,
            "dda_block_length": int(selections["dda_sgd"][group]["block_length"]),
            **{name + "_mean_error": values.mean() for name, values in errors.items()},
            **{name + "_sample_sd": values.std(ddof=1) for name, values in errors.items()},
            "dsgd_over_dda": errors["dsgd"].mean() / errors["dda_sgd"].mean(),
            "dat_over_dda": errors["dat_sgd"].mean() / errors["dda_sgd"].mean(),
            "dda_beats_dsgd_seeds": int((errors["dda_sgd"] < errors["dsgd"]).sum()),
            "dda_beats_dat_seeds": int((errors["dda_sgd"] < errors["dat_sgd"]).sum()),
            "num_seeds": len(seeds)})
    write_csv(output / "summary.csv", summaries)
    lines = ["# Frozen-parameter evaluation on fresh seeds", "",
             f"Seeds {list(seeds)} were not used to select any learning rate or block length. Dimension 50, σ²=ζ²=1, shared initialization, 100,000 gradient/gossip rounds per worker. This is a targeted {len(groups)}-configuration validation, not a repeat of all four variance settings.", "",
             "| Workers | Graph | B | DDA mean error | DSGD / DDA | DAT / DDA | DDA wins vs DSGD | DDA wins vs DAT |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in summaries:
        lines.append(f"| {row['workers']} | {row['topology']} | {row['dda_block_length']} | {row['dda_sgd_mean_error']:.5g} | {row['dsgd_over_dda']:.3g} | {row['dat_over_dda']:.3g} | {row['dda_beats_dsgd_seeds']}/{len(seeds)} | {row['dda_beats_dat_seeds']}/{len(seeds)} |")
    lines += ["", "Ratios compare means across the fresh seeds. All per-seed errors and frozen hyperparameters are in [candidates.csv](candidates.csv); means and sample standard deviations are in [summary.csv](summary.csv). Every final error was recomputed from the saved output and every optimum and initial point was checked against its freshly sampled paired problem.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dda", "dsgd", "dat", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3, 4, 5, 6, 7])
    parser.add_argument("--workers", type=int, nargs="+", default=[9, 25, 100])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--reuse-run", type=Path, action="append", help="Reuse exactly matching frozen-parameter trials; may be repeated")
    args = parser.parse_args()
    validate(args.dda, args.dsgd, args.dat, args.output, tuple(args.seeds), tuple(args.workers), args.jobs, args.reuse_run)


if __name__ == "__main__":
    main()
