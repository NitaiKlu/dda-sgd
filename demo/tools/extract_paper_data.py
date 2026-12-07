#!/usr/bin/env python3
"""Extract the tuned hyperparameters and final errors behind the paper's
synthetic least-squares experiment (table + figure) from the archived CSVs.

Reads (read-only):  dda-sgd/experiments/synthetic/results/<run>/{config.json,candidates.csv}
Writes:             demo/server/data/paper_results.json

Selection rule: per config, pick the learning rate (and for DDA jointly the
block length B) minimizing the MEAN final_error over seeds 0,1,2; report mean
and sample std (ddof=1). Non-finite errors are written as null.

Run with:  PYTHONDONTWRITEBYTECODE=1 python -B demo/tools/extract_paper_data.py
"""
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.dirname(HERE)
RESULTS = os.path.normpath(os.path.join(
    DEMO, "..", "dda-sgd", "experiments", "synthetic", "results"))
OUT = os.path.join(DEMO, "server", "data", "paper_results.json")

WORKERS = [4, 9, 25, 49, 100]
TOPOLOGIES = ["ring", "torus_unique"]
VARIANCES = [1.0, 10.0]
SEEDS = [0, 1, 2]
LEARNING_RATES = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]
BLOCK_LENGTHS = [1, 2, 4, 5, 10, 16, 20, 25, 50, 100, 200, 250, 400, 500,
                 625, 1000, 1250, 2000, 2500, 5000]

# Run directories per method. For DDA constant momentum the 20-value B grid is
# the union of three runs (identical code/config apart from the B list).
SOURCES = {
    "dsgd": ["dda_dsgd_shared_baseline"],
    "dat_sgd": ["dat_sgd_normal"],
    "dda_constant": ["dda_m09_simple_grid", "dda_b_dense_symmetric", "dda_m09_full"],
    "dda_theorem": ["dda_b_paper_symmetric"],
}

# Paper table, sigma^2 = zeta^2 = 1: (mean, std, B) per method.
PAPER_TABLE = {
    "ring": {
        4:   [("4.8e-6", "0.6"), ("1.3e-5", "0.3"), ("3.1e-8", "0.6", 500), ("5.0e-7", "0.6", 200)],
        9:   [("3.0e-4", "0.8"), ("6.4e-6", "0.2"), ("4.7e-9", "1.4", 250), ("9.1e-8", "3.6", 250)],
        25:  [("6.1e-3", "0.9"), ("6.8e-6", "0.5"), ("1.0e-9", "0.2", 400), ("2.8e-8", "0.7", 400)],
        49:  [("1.9e-2", "0.2"), ("3.0e-5", "0.3"), ("6.3e-10", "1.3", 400), ("1.4e-8", "0.2", 400)],
        100: [("4.3e-2", "0.2"), ("6.7e-4", "0.8"), ("9.2e-5", "1.0", 1000), ("6.0e-7", "3.0", 625)],
    },
    "torus_unique": {
        4:   [("5.8e-6", "0.4"), ("1.3e-5", "0.3"), ("3.1e-8", "0.6", 500), ("5.0e-7", "0.6", 200)],
        9:   [("9.4e-6", "1.8"), ("7.0e-6", "0.6"), ("4.7e-9", "1.4", 250), ("9.1e-8", "3.6", 250)],
        25:  [("5.6e-5", "0.3"), ("2.7e-6", "0.8"), ("1.0e-9", "0.2", 400), ("2.8e-8", "0.7", 400)],
        49:  [("1.4e-4", "0.2"), ("1.7e-6", "0.3"), ("6.3e-10", "1.3", 400), ("1.4e-8", "0.2", 400)],
        100: [("3.7e-4", "0.4"), ("9.1e-7", "0.9"), ("3.0e-10", "0.4", 400), ("8.1e-9", "1.6", 200)],
    },
}
METHOD_ORDER = ["dsgd", "dat_sgd", "dda_constant", "dda_theorem"]


def check_config(run, method):
    with open(os.path.join(RESULTS, run, "config.json")) as fh:
        raw = json.load(fh)
    cfg = dict(raw)
    cfg.update(raw.get("config", {}))
    problems = []
    if cfg.get("initialization") != "normal":
        problems.append("initialization=%r" % cfg.get("initialization"))
    if cfg.get("dimension") != 50 or cfg.get("iterations") != 100000:
        problems.append("dimension/iterations")
    if method.startswith("dda"):
        want_paper = method == "dda_theorem"
        if (cfg.get("momentum_schedule") == "paper") != want_paper:
            problems.append("momentum_schedule=%r" % cfg.get("momentum_schedule"))
        if not want_paper and cfg.get("optimization_momentum") != 0.9:
            problems.append("optimization_momentum=%r" % cfg.get("optimization_momentum"))
    if problems:
        sys.exit("config mismatch in %s: %s" % (run, ", ".join(problems)))


def load_runs(method):
    """Return {(topo, M, s, z, B, lr): {seed: error}} merged across runs."""
    table = {}
    overlaps = 0
    for run in SOURCES[method]:
        check_config(run, method)
        with open(os.path.join(RESULTS, run, "candidates.csv")) as fh:
            for row in csv.DictReader(fh):
                if row["topology"] not in TOPOLOGIES:
                    continue
                seed = int(row["seed"])
                if seed not in SEEDS:
                    continue
                b = int(row["block_length"]) if "block_length" in row else None
                key = (row["topology"], int(row["workers"]), float(row["noise_variance"]),
                       float(row["heterogeneity_variance"]), b, float(row["learning_rate"]))
                err = float(row["final_error"])
                cell = table.setdefault(key, {})
                if seed in cell:
                    overlaps += 1
                    prev = cell[seed]
                    same = (prev == err) or (math.isfinite(prev) and math.isfinite(err)
                                             and abs(prev - err) <= 1e-12 * max(abs(prev), abs(err)))
                    if not same:
                        sys.exit("overlap mismatch %s %r seed %d: %r vs %r" % (method, key, seed, prev, err))
                else:
                    cell[seed] = err
    return table, overlaps


def stats(errs):
    vals = [errs[s] for s in SEEDS]
    if not all(math.isfinite(v) for v in vals):
        return math.inf, math.inf
    mean = math.fsum(vals) / len(vals)
    try:
        var = math.fsum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    except OverflowError:  # finite but astronomically large (near-divergent) runs
        var = math.inf
    std = math.sqrt(var)
    if not math.isfinite(mean):
        return math.inf, math.inf
    return mean, std


def fin(x):
    return x if (x is not None and math.isfinite(x)) else None


def paper_fmt(mean, std):
    """Format as the paper does: m.m(s.s)e-k with std scaled by mean's exponent."""
    m = "%.1e" % mean
    mant, exp = m.split("e")
    std_scaled = std / 10 ** int(exp)
    return "%s(%.1f)e%d" % (mant, std_scaled, int(exp))


def main():
    grids = {}
    for method in METHOD_ORDER:
        table, overlaps = load_runs(method)
        grids[method] = table
        print("%-13s runs=%s  overlapping (cell,seed) entries checked equal: %d"
              % (method, ",".join(SOURCES[method]), overlaps))

    configs, sensitivity = [], []
    for method in METHOD_ORDER:
        table = grids[method]
        is_dda = method.startswith("dda")
        bs = BLOCK_LENGTHS if is_dda else [None]
        for topo in TOPOLOGIES:
            for m in WORKERS:
                for s in VARIANCES:
                    for z in VARIANCES:
                        best = None
                        for b in bs:
                            best_b = None
                            for lr in LEARNING_RATES:
                                key = (topo, m, s, z, b, lr)
                                errs = table.get(key)
                                if errs is None or sorted(errs) != SEEDS:
                                    sys.exit("missing candidate %s %r (seeds %r)"
                                             % (method, key, None if errs is None else sorted(errs)))
                                mean, std = stats(errs)
                                cand = (mean, std, lr, b, errs)
                                if best_b is None or mean < best_b[0]:
                                    best_b = cand
                                if best is None or mean < best[0]:
                                    best = cand
                            if is_dda:
                                sensitivity.append({
                                    "schedule": "constant" if method == "dda_constant" else "theorem",
                                    "topology": topo, "workers": m,
                                    "noise_variance": s, "heterogeneity_variance": z,
                                    "block_length": b,
                                    "learning_rate": best_b[2] if math.isfinite(best_b[0]) else None,
                                    "mean_final_error": fin(best_b[0]),
                                })
                        mean, std, lr, b, errs = best
                        configs.append({
                            "method": method, "topology": topo, "workers": m,
                            "noise_variance": s, "heterogeneity_variance": z,
                            "learning_rate": lr if math.isfinite(mean) else None,
                            "block_length": b,
                            "mean_final_error": fin(mean), "std_final_error": fin(std),
                            "seed_final_errors": {str(k): fin(errs[k]) for k in SEEDS},
                        })

    assert len(configs) == 160, len(configs)

    # Verification against the paper table (sigma^2 = zeta^2 = 1).
    index = {(c["method"], c["topology"], c["workers"], c["noise_variance"],
              c["heterogeneity_variance"]): c for c in configs}
    mismatches = []
    print("\nVerification vs paper table (sigma^2=zeta^2=1): ours | paper")
    print("%-13s %4s  %-38s %-38s %-38s %-38s" % ("topology", "M", *METHOD_ORDER))
    for topo in TOPOLOGIES:
        for m in WORKERS:
            cells = []
            for i, method in enumerate(METHOD_ORDER):
                c = index[(method, topo, m, 1.0, 1.0)]
                ref = PAPER_TABLE[topo][m][i]
                rm, re = ref[0].split("e")
                want = "%s(%s)e%d" % (rm, ref[1], int(re))
                got = paper_fmt(c["mean_final_error"], c["std_final_error"])
                if method.startswith("dda"):
                    want += " [%d]" % ref[2]
                    got += " [%d]" % c["block_length"]
                ok = got == want
                if not ok:
                    mismatches.append((topo, m, method, got, want))
                cells.append("%s %s | %s" % ("OK " if ok else "BAD", got, want))
            print("%-13s %4d  %s" % (topo, m, "  ".join("%-38s" % x for x in cells)))
    n = len(TOPOLOGIES) * len(WORKERS) * len(METHOD_ORDER)
    print("\n%d/%d cells match" % (n - len(mismatches), n))
    for mm in mismatches:
        print("MISMATCH", mm)

    out = {
        "source": SOURCES,
        "grid": {"learning_rates": LEARNING_RATES, "block_lengths": BLOCK_LENGTHS},
        "configs": configs,
        "dda_block_sensitivity": sensitivity,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, separators=(",", ":"), allow_nan=False)
    print("wrote %s (%d configs, %d sensitivity rows)" % (OUT, len(configs), len(sensitivity)))
    assert not mismatches, "%d paper-table cells differ" % len(mismatches)


if __name__ == "__main__":
    main()
