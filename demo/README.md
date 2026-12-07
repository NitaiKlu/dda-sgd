# DDA-SGD live poster demo

An offline web page that runs DDA-SGD, D-SGD and DAT-SGD on the same network, data and
noise, using the paper's own code (`../dda-sgd/`, imported read-only), and animates the
result in the poster's visual style.

## Launch

**Double-click `Start Demo.command`** (in Finder, inside `demo/`). A Terminal window
starts the local server and Chrome opens at <http://127.0.0.1:8765/> after ~3 s.
Close the Terminal window (or press Ctrl-C in it) to stop.

First-time setup, from the repository root:

```bash
python3 -m venv demo/.venv && demo/.venv/bin/python -m pip install -r demo/requirements.txt
```

From a terminal instead of Finder:

```bash
"demo/Start Demo.command"
```

* Works with networking off: the server listens on 127.0.0.1 only, the page loads no
  fonts, scripts or images from anywhere else.
* Needs: Python 3.9+ with numpy 2.0.2 in `demo/.venv` (setup above), and the sibling
  folder `../dda-sgd/`, whose code is imported, never modified.
* If macOS refuses to open the `.command` file the first time, right-click → Open.
* Launching again while it runs just reopens the browser tab.

## At the booth

| Key | Action |
|---|---|
| `Space` | Play / pause |
| `R` | Reset to the start screen |
| `S` | Story mode (captions, default) ⇄ Explore mode (settings drawer) |
| `E` | Open/close settings · `F` fullscreen |
| `1` | Ring, 25 workers — strongest single run (paper setting) |
| `2` | Torus, 100 workers · `3` Ring, 100 workers (theorem schedule) |
| `4` | Torus, 9 workers (fast) · `5` Ring, 25 workers, ζ²=10 (D-SGD collapses, DDA-SGD unaffected) |

In story mode the page returns to the start screen 90 s after a result if nobody touches it.

### Suggested 30-second script

1. *(start screen, ring 25)* "Each dot is a machine with its own data. There's no
   central server: they can only average with their neighbours. Three algorithms, same
   network, same data, same noise. Press play."
2. *(colours appear)* "Colour shows how far each machine's model is from the group
   average; pale means they agree. The baselines start fast, but their machines keep
   disagreeing."
   *(while it tunes, ~10–25 s)* "First every algorithm tries a whole range of step sizes on
   this exact run; each thin line is one try. Then we replay the best one of each."
3. *(slow-motion caption, DDA panel highlighted)* "Ours does two things at once: it
   averages a big batch of gradients at a fixed point while gossip syncs the machines,
   and both the optimization and the gossip are accelerated. So it starts slower…"
4. *(last decade)* "…and then it takes off: error around 10⁻⁹ at the finish, thousands of
   times lower than the best previous method."
5. *(results)* "And that's not a lucky run: here's the paper's plot. As you add machines
   our error keeps dropping (on the ring up to 49 machines, on the torus all the way to
   100); in theory this holds up to √ρ·N^{3/4} machines, which we prove is optimal."
   Optional: press `5` to show that more data heterogeneity hurts D-SGD 10× and leaves
   ours unchanged, or `S` and let them edit the network.

## What is computed

* Problem, seeds, step sizes: exactly the paper's synthetic least-squares setup
  (d = 50, 10⁵ rounds, `SeedSequence([seed, M, d])`), simulated by loops that call the
  original step functions (`server/engine.py` mirrors `run.simulate` and
  `dda_run.simulate_dda` line for line).
* **Step sizes are tuned on every run, for every method, the same way** (the "fan"). Play
  first runs each method for the full 10⁵ rounds with every step size in its window of a
  half-decade grid 10⁻⁶, 3·10⁻⁶, …, 10⁻¹ (D-SGD 10⁻⁶…3·10⁻³, DAT-SGD 10⁻⁵…3·10⁻²,
  DDA-SGD 10⁻⁵…10⁻²; plus the paper's selected value on paper settings). All tries share
  the data and the gradient noise. If a method's best is the smallest or largest value it
  tried, the next grid value beyond it is run too, until the best is interior (or the grid
  ends). The lowest final error wins, is drawn bold, and is replayed in the networks; the
  other tries stay as thin lines. The runs are spread over 9 processes
  (`server/workers.py`).
* **DDA-SGD's block length B and schedule** on paper settings (unedited ring/torus,
  M ∈ {4, 9, 25, 49, 100}, σ², ζ² ∈ {1, 10}) are the ones the paper selected —
  `server/data/paper_results.json`, extracted from the archived results by
  `tools/extract_paper_data.py`, which checks all 40 cells of the paper's table.
* **Exploratory settings** (anything else) are labelled as such: with ≤ 25 workers B is
  tuned on the run too; larger ones borrow B from the nearest paper setting.
* Extra graphs (path, grid, complete, star, random, edited links) use Metropolis weights
  1/(1+max degree), which coincide with the paper's 1/3 (ring) and 1/5 (torus).
* DDA-SGD's curve is drawn at the end of each block (as in the paper's convergence
  figure). During the story, its panel replays one block in slow motion so you can
  see the gossip sync the workers.

## Tests (all in `tests/`, outputs saved next to them)

```bash
cd demo && .venv/bin/python -B tests/test_equivalence.py
```

* `test_equivalence.py` → `equivalence_results.txt`: engine vs. original code with
  identical inputs (144 cases × 7 step sizes: **identical, 0 difference**); 28 full
  10⁵-round runs vs. the archived paper numbers (**max relative difference 3.4·10⁻¹⁰**);
  generic-graph path vs. original topology (≤ 1·10⁻¹⁰, round-off).
* `test_trends.py` → `trends_results.txt`: the paper's claims (13/13 pass).
* `test_fan_windows.py` → `fan_windows_results.txt`: on all 40 paper settings, the demo's
  window-and-extend rule picks the same step size as an exhaustive run over the whole grid.
* `bench.py` → `bench_results.txt`: time-to-result through the API (server running).
* `ui_screenshots.py`: drives every screen in headless Chrome, writes `screenshots/`.

## Limitations

* Only the paper's least-squares problem; L and R are read-outs, not knobs (they are
  properties of the random data: L ≈ 210, R ≈ 7).
* Off-paper settings are exploratory; live tuning picks the best of the paper's grid on
  the current seed only. On edited graphs Metropolis weights can make ρ *smaller* when
  you add a link (the endpoints' other weights shrink).
* Fixed 10⁵ rounds and d = 50; at most 100 workers; the directed one-peer exponential
  graph is not offered (DDA-SGD's theory needs a fixed symmetric P, and it diverges there
  for M ≥ 49 in the archived runs).
* Step sizes are tuned on the seed being shown (the paper tuned on the mean of 3 seeds),
  so each method's result is slightly optimistic, equally for all three. D-SGD's best
  step size is usually 3·10⁻⁶, far below the paper's grid (whose smallest value, 10⁻⁴, it
  always picked): the demo's D-SGD is therefore 100–900× better than the paper's.
