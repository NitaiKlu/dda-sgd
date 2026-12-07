"""Choose the step-size fan, block length and schedule for a run, and say where they came from.

Step sizes: every method is tuned on this run. Each tries a window of a shared
half-decade grid (FAN_WINDOWS, chosen to bracket where each method's best step size
lies, see tests/test_fan_windows.py) plus, on paper settings, the value the paper
selected. All candidates see the same data and the same gradient noise; the lowest
final error wins (the paper's selection rule, on this seed).

DDA-SGD's block length B and momentum schedule:
1. "paper": unedited ring or torus, M in {4, 9, 25, 49, 100}, sigma^2 and zeta^2 in
   {1, 10}: the B and schedule the paper selected (mean over 3 seeds), read from
   data/paper_results.json (extracted from the archived results by
   tools/extract_paper_data.py).
2. "live": any other setting with M <= LIVE_TUNE_MAX_WORKERS: B is tuned on this run
   jointly with the step size.
3. "borrowed": larger off-grid settings reuse the B of the nearest paper setting.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "paper_results.json"
PAPER_WORKERS = (4, 9, 25, 49, 100)
PAPER_VARIANCES = (1.0, 10.0)
LEARNING_RATES = (0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1)   # the paper's grid
FAN_GRID = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
# Starting windows. If a method's best step size lands on the edge of what it tried, the
# pool extends the fan one grid value outward until the best is interior (workers.py).
FAN_WINDOWS = {"dsgd": (1e-6, 3e-3), "dat_sgd": (1e-5, 3e-2), "dda": (1e-5, 1e-2)}
LIVE_BLOCKS = (100, 200, 250, 400, 500, 625, 1000, 1250)
ADVANCED_BLOCKS = (10, 25, 50, 100, 200, 250, 400, 500, 625, 1000, 1250, 2000, 2500)
LIVE_TUNE_MAX_WORKERS = 25
METHODS = ("dsgd", "dat_sgd", "dda")


@lru_cache(maxsize=1)
def paper() -> dict:
    return json.loads(DATA.read_text())


def _config(method, topology, workers, sigma2, zeta2):
    for c in paper()["configs"]:
        if (c["method"], c["topology"], c["workers"], c["noise_variance"], c["heterogeneity_variance"]) == \
                (method, topology, workers, sigma2, zeta2):
            return c
    raise KeyError((method, topology, workers, sigma2, zeta2))


def _sensitivity(schedule, topology, workers, sigma2, zeta2, block):
    for row in paper()["dda_block_sensitivity"]:
        if (row["schedule"], row["topology"], row["workers"], row["noise_variance"],
                row["heterogeneity_variance"], row["block_length"]) == (schedule, topology, workers, sigma2, zeta2, block):
            return row
    return None


def _nearest(value, options):
    return min(options, key=lambda option: abs(math.log(option) - math.log(value)))


def paper_topology_name(preset):
    return {"ring": "ring", "torus": "torus_unique"}.get(preset)


def is_paper_setting(s) -> bool:
    return (not s["edited"] and s["preset"] in ("ring", "torus") and s["workers"] in PAPER_WORKERS
            and float(s["sigma2"]) in PAPER_VARIANCES and float(s["zeta2"]) in PAPER_VARIANCES)


def fan_rates(method, extra=()):
    low, high = FAN_WINDOWS[method]
    rates = {r for r in FAN_GRID if low * (1 - 1e-9) <= r <= high * (1 + 1e-9)}
    rates |= {float(r) for r in extra if r}
    return tuple(sorted(rates))


def make_plan(s: dict, spectral_gap: float, gap_of=None) -> dict:
    """Return {method: {...params, candidates}, "mode": ..., "source": text}.

    ``gap_of(name, workers)`` gives the spectral gap of a paper topology (used to
    pick the closest family for borrowed values).
    """
    schedule_choice = s.get("schedule", "auto")
    block_choice = s.get("block", "auto")
    sigma2, zeta2, workers = float(s["sigma2"]), float(s["zeta2"]), int(s["workers"])

    if is_paper_setting(s):
        topology = paper_topology_name(s["preset"])
        return _from_paper(topology, workers, sigma2, zeta2, schedule_choice, block_choice, "paper",
                           f"Paper setting: B and schedule the paper selected (mean of 3 seeds) for "
                           f"{s['preset']}, M={workers}, σ²={sigma2:g}, ζ²={zeta2:g}; step sizes tuned on this run.")

    if workers <= LIVE_TUNE_MAX_WORKERS:
        schedule = "theorem" if schedule_choice == "theorem" else "constant"
        blocks = LIVE_BLOCKS if block_choice == "auto" else (int(block_choice),)
        blocks = tuple(b for b in blocks if 100_000 % b == 0)
        return {"mode": "live",
                "source": "Exploratory setting (not in the paper): every method's step size is tuned "
                          "live on this run; DDA-SGD's block length jointly"
                          f" over {{{', '.join(map(str, blocks))}}}.",
                "dsgd": {"rates": fan_rates("dsgd")},
                "dat_sgd": {"rates": fan_rates("dat_sgd")},
                "dda": {"rates": fan_rates("dda"), "blocks": blocks, "schedule": schedule}}

    # Borrow from the nearest paper setting.
    near_workers = _nearest(workers, PAPER_WORKERS)
    if s["preset"] in ("ring", "torus"):
        topology = paper_topology_name(s["preset"])
    elif gap_of is not None:
        topology = min(("ring", "torus_unique"),
                       key=lambda name: abs(math.log(gap_of(name, near_workers)) - math.log(spectral_gap)))
    else:
        topology = "ring"
    near_sigma, near_zeta = _nearest(sigma2, PAPER_VARIANCES), _nearest(zeta2, PAPER_VARIANCES)
    label = {"ring": "ring", "torus_unique": "torus"}[topology]
    return _from_paper(topology, near_workers, near_sigma, near_zeta, schedule_choice, block_choice, "borrowed",
                       f"Exploratory setting (not in the paper). Too large to tune B live, so it uses the B "
                       f"tuned for the nearest paper setting: {label}, M={near_workers}, σ²={near_sigma:g}, "
                       f"ζ²={near_zeta:g}; step sizes tuned on this run.")


def _from_paper(topology, workers, sigma2, zeta2, schedule_choice, block_choice, mode, source):
    plan = {"mode": mode, "source": source}
    for method in ("dsgd", "dat_sgd"):
        c = _config(method, topology, workers, sigma2, zeta2)
        plan[method] = {"rates": fan_rates(method, (c["learning_rate"],)), "paper_rate": c["learning_rate"],
                        "paper_error": c["mean_final_error"]}
    constant = _config("dda_constant", topology, workers, sigma2, zeta2)
    theorem = _config("dda_theorem", topology, workers, sigma2, zeta2)
    if schedule_choice == "auto":
        chosen = constant if constant["mean_final_error"] <= theorem["mean_final_error"] else theorem
    else:
        chosen = theorem if schedule_choice == "theorem" else constant
    schedule = "theorem" if chosen is theorem else "constant"
    entry = {"schedule": schedule, "rates": fan_rates("dda", (chosen["learning_rate"],)),
             "blocks": (chosen["block_length"],), "paper_rate": chosen["learning_rate"],
             "paper_error": chosen["mean_final_error"]}
    if block_choice != "auto":
        block = int(block_choice)
        row = _sensitivity(schedule, topology, workers, sigma2, zeta2, block)
        if row and row["learning_rate"] is not None:
            entry.update(rates=fan_rates("dda", (row["learning_rate"],)), blocks=(block,),
                         paper_rate=row["learning_rate"], paper_error=row["mean_final_error"])
        else:
            entry.update(rates=fan_rates("dda"), blocks=(block,), paper_rate=None, paper_error=None,
                         warning=f"In the paper's runs, B={block} diverged for every step size here.")
    if mode == "borrowed":  # the paper's step sizes belong to another setting: don't add them
        for method in ("dsgd", "dat_sgd"):
            plan[method] = {"rates": fan_rates(method)}
        entry.update(rates=fan_rates("dda"), paper_rate=None, paper_error=None)
    plan["dda"] = entry
    plan["schedule_note"] = ("Auto: the paper's better DDA-SGD schedule for this setting"
                             if schedule_choice == "auto" else "")
    return plan
