# DDA-SGD poster demo — plan (Phases 2 and 3)

Approved defaults from Phase 1: Python local engine that imports the original code;
constant-momentum DDA-SGD by default with a theorem-schedule option ("Auto" picks the
schedule the paper found better for that setting); L, R, ρ shown as readouts; σ², ζ²
continuous over 0.1–10 with an "exploratory" badge off the paper grid; extra graph
presets with Metropolis weights; the one-peer exponential graph excluded; 10⁵ rounds,
up to 100 nodes; bundled `demo/.venv`; Chrome on the laptop screen.

---

## Phase 2 — UX / UI

### Visual language (taken from the poster)
* White page, lavender panels `#f6f5fa`, pink callouts `#f7e7ee`, crimson accent
  `#b03a66` for headings and for **DDA-SGD**, near-black text `#111`.
* Node colour = the worker's deviation from the network average, on the poster's
  diverging scale: crimson-pink (below average) ↔ white ↔ blue `#5b63c4` (above
  average); **pale = workers agree**. Same legend wording as the poster.
* Rounded sans font stack (Nunito Sans if installed, else Avenir Next / system UI);
  no web fonts are loaded. Base size 20 px, headings 34–44 px: readable from 1–2 m.
* Method colours: DDA-SGD crimson `#b03a66` (thick line), DAT-SGD teal `#2f8f83`,
  D-SGD amber `#c7832a`. Node colours never use these hues.

### Layout (one page, 16:10 laptop, no scrolling)
```
┌──────────────────────────────────────────────────────────────────────────┐
│ DDA-SGD · live         [Story | Explore]   presets: Ring25 Torus100 ... │
├───────────────┬───────────────┬───────────────┬──────────────────────────┤
│  D-SGD        │  DAT-SGD      │  DDA-SGD      │  Setup drawer (Explore)  │
│  network      │  network      │  network      │  graph · nodes · σ² · ζ² │
│  (same graph) │               │  block t, s/B │  seed · schedule · B     │
├───────────────┴───────────────┴───────────────┤  readouts: ρ, L, R, N    │
│  error vs rounds (log-log), finish line 10⁵   │  tuning source badge     │
│  round counter · compute progress             │                          │
└───────────────────────────────────────────────┴──────────────────────────┘
```

### Screens and states
1. **Idle / attract.** Default 25-node ring drawn three times, nodes pale. Big
   crimson **▶ Play** and one line: *"Same network, same data, same noise. Which
   algorithm gets closest to the answer in 100,000 rounds?"* After 90 s without
   input on the results screen the page returns here.
2. **Setup (Explore mode)** — right drawer:
   * Graph preset: ring, torus (paper); path, grid, complete, star, random
     (beyond the paper, badge "not in paper").
   * Nodes: 4–100 (torus snaps to 4, 9, 16 … 100; grid snaps to rectangles).
   * Edit edges: click a node, then another → toggle that edge. Disconnected
     graph ⇒ Play disabled with "the network must be connected".
   * Gradient noise σ²: 0.1, 0.3, 1, 3, 10 (default 1).
   * Data heterogeneity ζ²: 0.1, 0.3, 1, 3, 10 (default 1).
   * Seed: 0, 1, 2 (the paper's seeds).
   * DDA-SGD schedule: Auto (default) / constant momenta / theorem schedule.
   * Advanced (collapsed): block length B — Auto or a value from the paper grid
     {50 … 2500}; shows warning "short blocks do not reach consensus".
   * Readouts: spectral gap ρ, L (largest local smoothness), R = ‖x₀ − x*‖,
     N = 10⁵·M samples, and a badge: **Paper setting** (tuned values from the
     paper) / **Exploratory** (tuned live, or borrowed — stated which).
3. **Running.** Play → compute starts on the server (three processes, one per
   algorithm). The playback starts as soon as the first frames arrive and moves
   through rounds on a **log-time** scale (~15 s from round 1 to 100,000), never
   ahead of computed data. Animated: node colours per frame; edges pulse once per
   gossip round; DDA-SGD panel shows "block t · gossip s/B" and a ring that fills
   while the block runs, with the caption "sampling at a fixed query point while
   gossiping". Error curves draw up to the playback cursor; a compute-progress chip
   shows server progress (and "tuning step sizes …" when tuning live).
4. **Results.** Scoreboard of final errors on a log bar scale with ×-factors
   ("DDA-SGD error is 1,600× lower than DAT-SGD"), the parameters used and their
   source, and the paper's **error-vs-number-of-workers** chart for this topology and
   noise setting with this run marked. If DDA-SGD is *not* best, the scoreboard says
   so and gives the likely reason (e.g. "B too short for this graph's mixing").
5. **Reset.** ↺ button or `R`: back to idle with the same settings.

### Story mode (default at the booth, ~30 s)
Captions appear at the top of the network panels as playback passes them:
1. (0 s) "25 workers, each with its own data. They only talk to their neighbours."
2. (~3 s) "Colour = how far a worker's model is from the group average. Pale = agree."
3. (~6 s, DDA panel highlighted) "DDA-SGD gathers B gradients at a fixed point while
   it gossips. It starts slow…"
4. (~11 s) "…and at the finish it is far more accurate: the gossip has synced every
   worker and the big minibatches have averaged out the noise."
5. Results card + the scaling chart: "More workers keep helping DDA-SGD."

### Presenter shortcuts
`Space` play/pause · `R` reset · `S` story ⇄ explore · `F` fullscreen ·
`1` 25-node ring (strongest single run) · `2` 100-node torus · `3` 100-node ring
(theorem schedule) · `4` 9-node torus (fast) · `5` heterogeneity ζ²=10 ring 25.
Presets also appear as buttons in the top bar.

### Ideal 30 s for a visitor
0 s Play → 1 s networks start flickering, D-SGD/DAT-SGD curves drop early →
6 s DDA-SGD visibly behind, caption explains → 12–15 s DDA-SGD plunges past both →
16 s scoreboard → remaining time: the presenter points at the scaling chart.

---

## Phase 3 — code plan

### Layout of `demo/`
```
demo/
  Start Demo.command        double-click launcher (runs the server, opens Chrome)
  README.md                 how to launch, troubleshoot, test
  PLAN.md                   this file
  .venv/                    bundled Python 3.9 + numpy 2.0.2
  server/
    app.py                  stdlib HTTP server on 127.0.0.1, JSON API, static files
    engine.py               simulation loops around the ORIGINAL step functions
    graphs.py               presets, Metropolis weights, spectral gap
    planner.py              which η / B / schedule to use and where it came from
    workers.py              three persistent worker processes, cancellation
    data/paper_results.json tuned values + final errors extracted from the archive
  web/  index.html  app.js  style.css      (no third-party code)
  tools/extract_paper_data.py              builds paper_results.json, checks paper table
  tests/  test_equivalence.py  test_trends.py  bench.py  offline_check.md
  screenshots/
```

### Reuse of `dda-sgd/` (read-only, imported, never copied or edited)
* `experiments.common.dsgd.dsgd_step`, `dat_sgd.dat_sgd_step`,
  `dda_sgd.{accelerated_gossip_step, dda_sgd_update, paper_gossip_momentum,
  paper_optimization_schedule}`, `topologies.Topology`,
  `synthetic.problem.LeastSquares`, `synthetic.run.record_steps`,
  `synthetic.dda_run.gossip_polynomials`.
* The engine's loops are line-for-line mirrors of `run.simulate` and
  `dda_run.simulate_dda` (same seeding `SeedSequence([seed, M, d]).spawn(3)`, same
  noise draw order, same divergence checks), plus hooks for progress, cancellation and
  per-node frames. Ring/torus presets use the original `Topology.mix`; edited or
  extra graphs use a duck-typed topology whose `mix` is a Metropolis matrix product.
* Python runs with `-B` / `sys.dont_write_bytecode = True`, so nothing is written
  inside `dda-sgd/`.

### Faithfulness checks
1. Same inputs ⇒ same histories: engine vs `simulate`/`simulate_dda` for several
   (topology, M, σ², ζ², seed, η, B, schedule), max relative difference reported.
2. End-to-end vs the archive: final errors equal the archived `candidates.csv` values
   for the same seed and hyperparameters.
3. Metropolis weights on an unedited ring/torus equal the original weights (1/3, 1/5).
4. Trends: on paper settings DDA-SGD beats both baselines; D-SGD grows with ζ²;
   DDA-SGD barely moves with ζ².

### Stack and why
Python stdlib server + numpy (exact numbers by construction, already measured fast
enough); plain HTML/SVG/Canvas/JS (no build step, no CDN, no dependency to bundle).

### Speed budget
Measured with the original code at 10⁵ rounds, d=50, one step size: M=25 ≈ 5 s and
M=100 ≈ 8 s when the three algorithms run in parallel; DDA-SGD uses the original
exact block-polynomial gossip backend. Worker processes are started and warmed up
at server launch. Playback overlaps computation. Live tuning (7 step sizes batched as
in the original code) is used only off the paper grid and only for M ≤ 25 (~10 s);
larger off-grid runs borrow the nearest paper setting's values and say so.
