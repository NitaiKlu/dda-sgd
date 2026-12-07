"""Behaviour: do the demo's results reproduce the paper's qualitative claims?

Part 1 checks the claims on the archived paper numbers the demo uses
(server/data/paper_results.json). Part 2 runs the demo engine live (seed 0,
paper hyperparameters) and checks the same trends on fresh computations.
Run: .venv/bin/python -B tests/test_trends.py
"""
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server"))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import engine  # noqa: E402
from dda_imports import Topology  # noqa: E402

PAPER = json.loads((HERE.parent / "server/data/paper_results.json").read_text())
CFG = {(c["method"], c["topology"], c["workers"], c["noise_variance"], c["heterogeneity_variance"]): c for c in PAPER["configs"]}
GRID = [(t, m, s, z) for t in ("ring", "torus_unique") for m in (4, 9, 25, 49, 100) for s in (1.0, 10.0) for z in (1.0, 10.0)]
results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def part1():
    err = lambda meth, *k: CFG[(meth, *k)]["mean_final_error"]  # noqa: E731
    wins = sum(min(err("dda_constant", *k), err("dda_theorem", *k)) < min(err("dsgd", *k), err("dat_sgd", *k)) for k in GRID)
    check("DDA-SGD beats both baselines in every paper configuration", wins == 40, f"{wins}/40")
    both = sum(err("dda_constant", *k) < min(err("dsgd", *k), err("dat_sgd", *k)) and err("dda_theorem", *k) < min(err("dsgd", *k), err("dat_sgd", *k)) for k in GRID)
    check("...with both momentum schedules", both == 40, f"{both}/40")
    const_dat = [err("dat_sgd", *k) / err("dda_constant", *k) for k in GRID]
    thm_dat = [err("dat_sgd", *k) / err("dda_theorem", *k) for k in GRID]
    check("constant momenta: >= 6x lower than DAT-SGD", min(const_dat) >= 6, f"min {min(const_dat):.1f}x, median {statistics.median(const_dat):.0f}x (paper: 6x, median 1.6e3x)")
    check("theorem schedule: >= 12x lower than DAT-SGD", min(thm_dat) >= 12, f"min {min(thm_dat):.1f}x, median {statistics.median(thm_dat):.0f}x (paper: 12.7x, median 94x)")
    zeta = [err("dda_constant", t, m, s, 10.0) / err("dda_constant", t, m, s, 1.0) for t, m, s, z in GRID if z == 1.0]
    zeta_d = [err("dsgd", t, m, s, 10.0) / err("dsgd", t, m, s, 1.0) for t, m, s, z in GRID if z == 1.0]
    check("DDA-SGD barely moves when zeta^2 x10; D-SGD ~x10", 0.8 < statistics.median(zeta) < 1.3 and statistics.median(zeta_d) > 5,
          f"median ratio DDA {statistics.median(zeta):.2f}, D-SGD {statistics.median(zeta_d):.1f} (paper: 1.00 and 10)")
    torus = [min(err("dda_constant", "torus_unique", m, 1.0, 1.0), err("dda_theorem", "torus_unique", m, 1.0, 1.0)) for m in (4, 9, 25, 49, 100)]
    check("torus: DDA-SGD keeps improving with more workers (4 -> 100)", all(a > b for a, b in zip(torus, torus[1:])), " > ".join(f"{v:.1e}" for v in torus))
    ring_dat = [err("dat_sgd", "ring", m, 1.0, 1.0) for m in (4, 9, 25, 49, 100)]
    check("ring: DAT-SGD's best M is 9 or 25", int(np.argmin(ring_dat)) in (1, 2), ", ".join(f"{v:.1e}" for v in ring_dat))


def live(case):
    method, name, workers, sigma2, zeta2 = case
    c = CFG[(method, name, workers, sigma2, zeta2)]
    problem, noise_seed, x0 = engine.build_problem(workers, zeta2, 0)
    steps = engine.default_steps()
    direction = engine.colour_direction(problem)
    topology = Topology(name, workers)
    rng = np.random.default_rng(noise_seed)
    if method in ("dsgd", "dat_sgd"):
        out = engine.run_baseline(problem, topology, (c["learning_rate"],), sigma2, engine.ITERATIONS, steps, rng,
                                  algorithm=method, initial_parameters=x0, direction=direction)
    else:
        out = engine.run_dda(problem, topology, (c["learning_rate"],), sigma2, engine.ITERATIONS, steps, rng,
                             block_length=c["block_length"], initial_parameters=x0, direction=direction,
                             momentum_schedule="paper" if method == "dda_theorem" else "constant")
    return case, float(out["error"][0, -1]), float(out["consensus"][0, -1])


def part2():
    cases = [(meth, t, m, s, z) for meth in ("dsgd", "dat_sgd", "dda_constant")
             for (t, m, s, z) in (("ring", 25, 1.0, 1.0), ("ring", 25, 1.0, 10.0), ("torus_unique", 49, 1.0, 1.0), ("ring", 9, 10.0, 1.0))]
    with ProcessPoolExecutor(6) as pool:
        out = {case: (e, cons) for case, e, cons in pool.map(live, cases)}
    for (t, m, s, z) in (("ring", 25, 1.0, 1.0), ("ring", 25, 1.0, 10.0), ("torus_unique", 49, 1.0, 1.0), ("ring", 9, 10.0, 1.0)):
        d, a, q = (out[(meth, t, m, s, z)][0] for meth in ("dsgd", "dat_sgd", "dda_constant"))
        check(f"live seed 0, {t} M={m} s2={s:g} z2={z:g}: DDA-SGD lowest", q < min(d, a),
              f"D-SGD {d:.2e}, DAT-SGD {a:.2e}, DDA-SGD {q:.2e}")
    d1, d10 = out[("dsgd", "ring", 25, 1.0, 1.0)][0], out[("dsgd", "ring", 25, 1.0, 10.0)][0]
    q1, q10 = out[("dda_constant", "ring", 25, 1.0, 1.0)][0], out[("dda_constant", "ring", 25, 1.0, 10.0)][0]
    check("live: zeta^2 x10 hurts D-SGD far more than DDA-SGD", d10 / d1 > 5 and q10 / q1 < 2, f"D-SGD x{d10 / d1:.1f}, DDA-SGD x{q10 / q1:.2f}")
    e, cons = out[("dda_constant", "torus_unique", 49, 1.0, 1.0)]
    check("live: DDA-SGD consensus distance is a tiny fraction of its error (torus 49)", cons / e < 1e-4, f"consensus/error = {cons / e:.1e} (paper: < 1e-4)")


if __name__ == "__main__":
    print("PART 1: archived paper numbers used by the demo")
    part1()
    print("PART 2: fresh runs of the demo engine")
    part2()
    print(f"{sum(results)}/{len(results)} checks passed")
