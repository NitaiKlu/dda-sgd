# DDA-SGD interactive demo

A web page that runs DDA-SGD, D-SGD and DAT-SGD on the same network, with the same data
and the same gradient noise, and animates them. Each dot is a worker; its colour shows
how far its model is from the group average (pale = the workers agree). Every number
comes from the paper's own code in [`../dda-sgd/`](../dda-sgd/), which the demo imports
and never modifies.

It runs in two ways:

* **Locally** (live): any network, number of workers, noise and heterogeneity.
* **In any browser** (no install): the [project page](https://nitaiklu.github.io/dda-sgd/)
  replays the five preset networks below, precomputed by the same code.

## Run it locally

Needs Python 3.9+ and numpy. First-time setup, from the repository root:

```bash
python3 -m venv demo/.venv && demo/.venv/bin/python -m pip install -r demo/requirements.txt
```

Then double-click `demo/Start Demo.command` in Finder, or from a terminal:

```bash
"demo/Start Demo.command"
```

The page opens at <http://127.0.0.1:8765/>. Press Ctrl-C or close the Terminal window
to stop; this also stops the worker processes. The server listens on 127.0.0.1 only and
the page loads nothing from the internet, so it works offline. If macOS blocks the
`.command` file the first time, right-click it and choose Open.

## Controls

| Key | Action |
|---|---|
| `Space` | Play / pause |
| `1`–`5` | Presets: ring 25 · torus 100 · ring 100 · torus 9 · ring 25 with ζ² = 10 |
| `R` | Back to the start screen |
| `S` | Story mode (captions) ⇄ Explore mode (settings: network, workers, σ², ζ², seed, schedule, B) |
| `E` · `F` | Settings drawer · full screen |

In Explore mode you can pick other graphs (path, grid, complete, star, random) and add or
remove links by clicking two workers.

## What happens when you press Play

1. **Tuning.** Every method runs the full 10⁵ rounds once per step size in its range of a
   shared half-decade grid (10⁻⁶ … 10⁻¹), plus the paper's choice on paper settings. All
   runs share the data and the noise. If the best step size is at the edge of the range,
   the next one beyond it is tried too. The runs are spread over up to 9 worker processes.
2. **Replay.** The lowest-error run of each method is replayed: in the networks, and in
   bold in the chart, over thin lines for every other step size tried.

DDA-SGD's block length B and momentum schedule are the paper's choices on paper settings
(ring or torus, M ∈ {4, 9, 25, 49, 100}, σ², ζ² ∈ {1, 10}). Other settings are marked
exploratory: B is tuned too for up to 25 workers, and taken from the nearest paper setting
above that.

**Presets are precomputed.** The 15 runs behind keys 1–5 (seeds 0–2) are stored in
[`web/data/presets/`](web/data/presets/) (2.3 MB), so they replay immediately. Any other
setting is tuned live, which on a 10-core MacBook takes about 20 s for 25 workers and
about a minute for 100 workers (`tests/bench_results.txt`), before the 13.5 s replay. If the code changes, the server notices (the stored
`manifest.json` records a fingerprint of the code) and recomputes the presets in the
background at startup (about 8 minutes).

## Suggested 30-second script

1. *(start screen)* "Each dot is a machine with its own data. No central server: they can
   only average with their neighbours. Three algorithms, same network, data and noise."
2. *(press Play; thin lines sweep in)* "Every algorithm got its step size tuned on this
   exact run; each thin line is one step size it tried. Now the best of each races."
3. *(slow-motion caption)* "Ours averages a big batch of gradients at a fixed point while
   accelerated gossip syncs the machines. So it starts slower…"
4. *(last decade)* "…then it takes off: error around 10⁻⁹, thousands of times lower than
   the best previous method."
5. *(results)* "And here is the paper's plot: as machines are added our error keeps
   dropping; in theory up to √ρ·N^{3/4} machines, which we prove is optimal."
   Optional: key `5` shows that 10× more heterogeneity hurts D-SGD 10× and leaves ours
   unchanged.

## Tests

From the repository root (each prints a report; the latest reports are saved as `demo/tests/*_results.txt`):

```bash
demo/.venv/bin/python -B demo/tests/test_equivalence.py
demo/.venv/bin/python -B demo/tests/test_trends.py
demo/.venv/bin/python -B demo/tests/test_fan_windows.py
```

* `test_equivalence.py`: the demo's simulation loops against the original code on the
  same inputs (identical, 0 difference), and 28 full runs against the archived paper
  numbers (max relative difference 3.4·10⁻¹⁰, round-off).
* `test_trends.py`: the paper's claims, on the archived numbers and on fresh runs (13/13).
* `test_fan_windows.py`: on all 40 paper settings, the step-size tuning picks the same
  step size as a search over the whole grid (120/120). Where D-SGD's best is the grid's
  smallest value (ring, 100 workers, ζ² = 10), smaller step sizes are worse (checked to 10⁻⁷).
* `bench.py` (server running) and `ui_screenshots.py` (headless Chrome, writes
  `screenshots/`): timings and a screenshot of every screen.

## Good to know

* Only the paper's problem: least squares, d = 50, 10⁵ rounds, up to 100 workers.
* Step sizes are tuned on the seed being shown (the paper averaged 3 seeds), which flatters
  all three methods equally. D-SGD's best step size is usually around 3·10⁻⁶, below the
  paper's grid, so the demo's D-SGD does 100–900× better than in the paper.
* Graphs other than the paper's ring and torus use Metropolis weights 1/(1 + max degree),
  which equal the paper's 1/3 and 1/5 on ring and torus.
* DDA-SGD's curve is drawn at block ends, as in the paper's figures.
