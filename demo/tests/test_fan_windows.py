"""Does the demo's step-size fan find the best step size of the whole grid?

The demo starts each method on a window of FAN_GRID (planner.FAN_WINDOWS, plus the
paper's value on paper settings) and extends outward while the winner is on an edge
(workers.Pool._extend). This test runs every method on the *whole* grid for all 40
paper settings (seed 0, the paper's B and schedule for DDA-SGD), then replays the
demo's window-and-extend rule on those numbers and checks it lands on the global
grid optimum. It also reports how often an extension was needed.
Run (machine otherwise idle, ~5-10 min): .venv/bin/python -B tests/test_fan_windows.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server"))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import engine  # noqa: E402
import planner  # noqa: E402
from dda_imports import Topology  # noqa: E402

GRID = planner.FAN_GRID
SETTINGS = [(t, m, s, z) for t in ("ring", "torus") for m in planner.PAPER_WORKERS
            for s in planner.PAPER_VARIANCES for z in planner.PAPER_VARIANCES]


def run(job):
    method, preset, workers, sigma2, zeta2, rate, block, schedule = job
    problem, noise_seed, x0 = engine.build_problem(workers, zeta2, 0)
    topology = Topology("ring" if preset == "ring" else "torus_unique", workers)
    direction = engine.colour_direction(problem)
    rng = np.random.default_rng(noise_seed)
    rates = GRID if rate is None else (rate,)
    if method == "dda":
        out = engine.run_dda(problem, topology, rates, sigma2, engine.ITERATIONS, engine.default_steps(), rng,
                             block_length=block, initial_parameters=x0, direction=direction,
                             momentum_schedule="paper" if schedule == "theorem" else "constant")
    else:
        out = engine.run_baseline(problem, topology, rates, sigma2, engine.ITERATIONS, engine.default_steps(), rng,
                                  algorithm=method, initial_parameters=x0, direction=direction)
    return job, {r: float(e) for r, e in zip(rates, out["error"][:, -1])}


def demo_rule(finals, start):
    """Replay workers.Pool: start window, then extend outward while the winner is on an edge."""
    tried = set(start)
    while True:
        ranked = sorted(tried)
        best = min(ranked, key=lambda r: finals[r] if np.isfinite(finals[r]) else np.inf)
        if best == ranked[0] and len(ranked) > 1:
            nxt = [g for g in GRID if g < best]
            nxt = nxt[-1] if nxt else None
        elif best == ranked[-1] and len(ranked) > 1:
            nxt = [g for g in GRID if g > best]
            nxt = nxt[0] if nxt else None
        else:
            nxt = None
        if nxt is None or nxt in tried:
            return best, len(tried) - len(set(start))
        tried.add(nxt)


def main():
    jobs, plans = [], {}
    for preset, workers, sigma2, zeta2 in SETTINGS:
        s = {"preset": preset, "workers": workers, "sigma2": sigma2, "zeta2": zeta2, "edited": False}
        plan = planner.make_plan(s, 0.0)
        plans[(preset, workers, sigma2, zeta2)] = plan
        for method in ("dsgd", "dat_sgd"):
            for rate in GRID + tuple(r for r in plan[method]["rates"] if r not in GRID):
                jobs.append((method, preset, workers, sigma2, zeta2, rate, None, None))
        dda = plan["dda"]
        jobs.append(("dda", preset, workers, sigma2, zeta2, None, dda["blocks"][0], dda["schedule"]))
        extra = [r for r in dda["rates"] if r not in GRID]
        for rate in extra:
            jobs.append(("dda", preset, workers, sigma2, zeta2, rate, dda["blocks"][0], dda["schedule"]))
    jobs.sort(key=lambda j: -j[2] * (1 if j[0] == "dda" else 10))
    finals = {}
    with ProcessPoolExecutor(9) as pool:
        for (method, preset, workers, sigma2, zeta2, *_), values in pool.map(run, jobs, chunksize=1):
            finals.setdefault((method, preset, workers, sigma2, zeta2), {}).update(values)
    failures, extensions = [], {"dsgd": 0, "dat_sgd": 0, "dda": 0}
    for key, plan in plans.items():
        for method in ("dsgd", "dat_sgd", "dda"):
            f = finals[(method, *key)]
            global_best = min(f, key=lambda r: f[r] if np.isfinite(f[r]) else np.inf)
            chosen, extended = demo_rule(f, plan[method]["rates"])
            extensions[method] += extended > 0
            status = "ok" if chosen == global_best else "MISS"
            if chosen != global_best:
                failures.append((method, key, chosen, global_best, f[chosen], f[global_best]))
            print(f"[{status}] {method:8s} {key}: demo η={chosen:g} ({f[chosen]:.2e}), grid optimum η={global_best:g} "
                  f"({f[global_best]:.2e}){f', extended {extended}x' if extended else ''}", flush=True)
    print(f"\nextensions needed (of 40 settings): {extensions}")
    print(f"{120 - len(failures)}/120 selections equal the full-grid optimum")
    for fl in failures:
        print("MISS", fl)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
