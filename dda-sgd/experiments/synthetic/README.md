# Synthetic least squares — DSGD, DAT-SGD and DDA-SGD

Start with the concise [results note](RESULTS.md) for the latest fixed-momentum
comparison, its scope and links to the retained figures and raw results.
For a fresh checkout, start with the [reproduction commands](../README.md).
Full raw grids and generated review ZIPs remain local; figures, tables and
run metadata are versioned. The commands below retain historical run locations;
use fresh output directories for reruns.

DSGD and DAT-SGD reimplement Algorithms 1–2 and the synthetic portion of Section 5.1 / Figure 1
of [Enhancing Parallelism in Decentralized Stochastic Convex Optimization](https://arxiv.org/pdf/2506.00961).
DDA-SGD follows Algorithm 1 of the accompanying manuscript (`body.tex` in the original workspace; the manuscript is not included here). Workers are simulated synchronously in NumPy, in
float64; no distributed runtime or GPU is required.

Completed full DAT-SGD sweeps and DSGD diagnostics are documented in
[`results/reproduction/REPORT.md`](results/reproduction/REPORT.md), with raw
trials and overlays. Independent standard-normal worker initialization recovers
DAT-SGD's worker-count trend in all four variance settings: ring is best at
M=25, torus and one-peer exponential at M=100. Median final-error differences
are 10–12%, with a maximum of 28%. This is a partial reproduction: independent
initialization differs from Algorithm 2's common-point input, and DSGD's
exponential curves agree with the separately labeled static graph diagnostic.
The [shared-point control](results/reproduction_shared/REPORT.md) documents
the remaining initialization discrepancy.

Further [seed replication and graph investigation](results/investigation/REPORT.md)
uses 17 additional seeds in the settings with the largest gaps. The 20-seed
DAT-SGD rate selection reduces the largest checked transient factor difference
there from 17.5× to 1.45×; final errors in those six configurations differ by
3–7%. All three-seed subsets are reported without selecting favorable seeds.
The one-peer DSGD gap and some four-worker endpoints remain unresolved.

## Run

From the repository root (Python 3.10 or later):

```sh
python3 -m venv experiments/.venv
experiments/.venv/bin/python -m pip install -r experiments/requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# Small end-to-end check, including all topologies, variance pairs, and seeds.
experiments/.venv/bin/python -m experiments.synthetic.run --preset smoke --output experiments/synthetic/results/smoke
experiments/.venv/bin/python -m experiments.synthetic.plot experiments/synthetic/results/smoke

# Full paper-sized sweep (1,260 individual learning-rate/seed trials).
experiments/.venv/bin/python -m experiments.synthetic.run --jobs 4 --output experiments/synthetic/results/paper
experiments/.venv/bin/python -m experiments.synthetic.plot experiments/synthetic/results/paper

# DAT-SGD using the same default topology/initialization conventions.
experiments/.venv/bin/python -m experiments.synthetic.run --algorithm dat_sgd --jobs 4 --output experiments/synthetic/results/paper_dat_sgd

# Numerical and end-to-end tests; no pytest dependency.
experiments/.venv/bin/python -m unittest discover -s experiments/synthetic/tests -v
```

The full sweep performs 100,000 iterations for every configuration and can take
considerable time. Learning rates run as a batch, sharing the same noise samples.
Choose a fresh output directory for each run; existing results are protected from
overwriting. NPZ files and CSV tables are saved after each completed group.
`--jobs 4` runs independent seed trials in four CPU processes, without changing
the simulated communication protocol or random samples. `--resume` reuses
completed NPZ trials; pass the exact original settings and output directory.
Interrupted NPZ writes are rerun. Configuration changes are rejected on resume.

CLI overrides work with either preset, for example:

```sh
python3 -m experiments.synthetic.run --workers 9 25 --iterations 10000 --seeds 0 1 2 --learning-rates 0.0001 0.001 0.01 --output experiments/synthetic/results/custom
```

## Model and protocol

Each worker has `f_i(w) = 0.5 ||A_i w - b_i||²`, where `A_i` is a 50×50
matrix with independent standard normal entries. There is **no** normalization
of `A_i` or the objective. A shared `x_sharp ~ N(0, I/d)` and local
`delta_i ~ N(0, zeta² I/d)` define `b_i = A_i (x_sharp - delta_i)`.
Each gradient query adds independent `N(0, sigma² I/d)` noise per worker.
The global optimum `x_star` is obtained by solving the stacked least-squares
problem; it is generally different from `x_sharp` when heterogeneity is nonzero.

DSGD computes all gradients at the current local iterates, takes local SGD
steps, then mixes the **updated** iterates. The default initialization is zero.
DSGD has no temporal averaging. DAT-SGD uses Algorithm 2 with constant unit
weights: evaluate `g_t` at query `x_t`; compute `w_local = w_t - eta*g_t`;
compute `x_local = ((t-1)*x_t + w_local)/t`; then gossip both local states with
the same `P_t`. The first round gives `x_local = w_local`. Its primary metric
is `mean_i ||x_i - x_star||²`, and its output model is the query `x`.
There is no momentum, clipping, or learning-rate schedule in either algorithm.

The paper preset uses:

| Setting | Values |
| --- | --- |
| Dimension | 50 |
| Workers | 4, 9, 25, 49, 100 |
| Iterations per trial | 100,000 |
| Noise variance `sigma²` | 1, 10 |
| Heterogeneity variance `zeta²` | 1, 10 |
| Learning rates | 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1 |
| Seeds | 0, 1, 2 |
| Topologies | Ring, square torus, one-peer exponential |

The primary metric is the mean local squared distance to `x_star`: evaluated
at `w_i` for DSGD and `x_i` for DAT-SGD. A single rate is selected for each
`(M, topology, sigma², zeta²)`
by minimizing the mean final error across seeds. Plots average the three runs
at that selected rate; error bars/bands show sample standard deviation.
Additional diagnostics are the squared error of the network-average model,
local disagreement, and global excess loss of the network-average model.

### Choices where the paper is underspecified

- Figure 1 labels its variance levels `sigma², zeta² ∈ {1, 10}`, while the prose
  says `sigma, zeta ∈ {1, 10}`. Defaults follow the figure. To follow the latter
  literally, pass `--noise-variances 1 100 --heterogeneity-variances 1 100`.
- The paper does not give the initial iterate, exact seed values, ring/torus
  weights, or whether rate selection is per seed or across seeds. The choices
  above are explicit reproduction conventions, not a claim of bitwise matching.
- `--initialization normal` uses one shared `N(0,I)` initial point, which is
  consistent with Algorithm 2's common initialization and the plotted initial
  error near 50. `--initialization normal_local` instead samples independent
  `N(0,I)` vectors for each worker. This is a separately labeled experiment
  hypothesis: it closely explains the early DSGD ring/torus curves, but differs
  from the pseudocode's common initial point. Both preserve data/noise streams.
- Ring uses `(self + left + right)/3`. Torus uses `(self + up + down + left +
  right)/5` with periodic boundaries. For the 2×2 torus, repeated directional
  neighbors retain their weights: self 1/5, each distinct neighbor 2/5.
- `torus_unique` is the explicit simple-graph alternative: self and each distinct
  neighbor get equal weights. At M=4 the weights are 1/3 each; at M≥9 it is
  identical to `torus`. It explains the original four-worker discrepancy.
- The one-peer exponential graph follows the cyclic-offset construction in
  [Ying et al., §4 and Appendix F](https://arxiv.org/pdf/2110.13363): half self,
  half the incoming peer at offset `2^(t mod ceil(log2 M))`, starting at offset
  1. This is a time-varying directed, doubly stochastic graph. Exact averaging
  over one cycle holds for powers of two; it is not assumed for other sizes.
- Data and noise use separate random streams. The same problem and noise are
  reused across rates and topologies within a configuration. Seeds depend only
  on seed, worker count, and dimension; changing loop order does not change runs.
- Unstable rates can occur in the paper's grid. Trials with nonfinite parameters
  or magnitudes above `1e100` are marked divergent, with infinite final error.
  They do not affect other trials. If every rate fails, the summary reports
  `all_rates_diverged` and plots omit that configuration.

## Saved results and extension points

- `config.json`: complete settings, conventions, RNG scheme, dependency versions.
- `candidates.csv`: all rates and seeds, final diagnostics, divergence step, NPZ path.
- `summary.csv`: selected rate, mean final error, sample SD, and selection status.
- `trials/*.npz`: logarithmically sampled trajectories (including step 0 and the
  exact final step), rates, final parameters, `x_star`, `x_sharp`, divergence steps.
  New runs also save `initial_parameters`. For DAT-SGD, `final_parameters`
  contains the evaluated query `x`; `final_latent_parameters` contains `w`.
- `final_error.png` and `convergence_{ring,torus,exponential}.png`: generated by
  the separate plotting command. Plotting can also inspect completed groups
  from an interrupted sweep.

`experiments/common/dsgd.py` accepts gradients and a mixing callable, without
knowing the objective. `experiments/common/topologies.py` implements the
communication operators on arrays shaped `(..., workers, parameters)`.
`experiments/synthetic/problem.py` owns synthetic data and evaluation;
`run.py` owns the sweep and persistence. A later `experiments/fmnist` can reuse
the communication definitions and update ordering with a suitable model/backend
adapter, while adding its own dataset, model, and training loop.
`experiments/common/dat_sgd.py` similarly owns only the two-state update and
gossip ordering. It accepts general nonnegative weights and their previous
cumulative sum; the synthetic runner fixes weights to one as in Section 5.1.

Code, reports, figures, CSV tables and metadata are versioned. Raw NPZ trials,
caches, downloaded paper source and generated sharing bundles are excluded by
the root `.gitignore`. Historical relative provenance paths beginning
`_local/experiments/` identify the original workspace location; the original
metadata and hashes are retained.

## Fixed-momentum Decentralized Doubly Accelerated SGD

`common/dda_sgd.py` implements the objective-independent accelerated gossip and
delayed primal/dual/query updates from repository `body.tex`, Algorithm 1.
`synthetic/dda_run.py` runs the practical **constant-momentum variant**, not the
theorem's horizon-dependent parameter schedule:

- Optimization momentum `m=0.9`, primal averaging weight `theta=0.1`. These
  satisfy `m=theta_t*(1-theta_{t-1})/theta_{t-1}` after startup. Setting every
  coefficient to 0.9 would break this identity. `m_0=0` initializes the delayed
  pipeline. The query compensation is `m*(1+m)=1.71`.
- Gossip momentum `beta_g=0.9`, stepsize `alpha_g=0.5`, restarted each block.
  Gossip is Nesterov extrapolation followed by the lazy neighbor average.
- The learning-rate grid specifies the **effective primal step**. The dual
  step is `eta_dual=eta/theta=10*eta`; fixing theta removes a separate scale.
- Only `(eta, B)` are tuned. The initial grid has seven existing rates and
  `B ∈ {1,4,16,100,500}`, selecting one pair per configuration by mean final
  local squared error over seeds 0,1,2. Different B values share the same
  chronological per-micro-round gradient-noise samples.
- The shared standard-normal initial point, quadratic data and RNG streams
  match the shared-initialization DSGD/DAT-SGD controls. Ring and torus are
  fixed symmetric graphs. The one-peer exponential graph is time-varying and
  directed; it is outside the manuscript's symmetric-matrix assumption and is
  simulated only with the explicit round-by-round recurrence.
- In each block, gradients are sampled at the fixed delayed `Q_t` while `X_t`
  is gossiped. The primal update uses the **unmixed** `X_t`. The returned state
  is the **mixed primal**, not the query, dual state or temporal average.
- The manuscript's final gossip block is charged to the common 100,000-round
  budget: `T=100000/B-1`, with `eta_T=theta_T=0`. All B terminal gradients are
  sampled and counted, but do not update the returned output. Thus DDA uses
  100,000 gradient samples and one-vector gossip rounds per worker, with
  `100000/B-1` optimization updates. DAT communicates two vectors per round.
  Recorded DDA curves show the current gossip copy `Y_t^(s)` at each saved
  micro-round; final errors always use the actual final output.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -m experiments.synthetic.dda_run --jobs 4 \
  --output experiments/synthetic/results/dda_m09_full

# Complete paired shared-initialization DSGD rate grid.
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -m experiments.synthetic.run --initialization normal \
  --topologies ring torus_unique --jobs 4 \
  --output experiments/synthetic/results/dda_dsgd_shared_baseline

# The existing results/dat_sgd_normal already contains the complete paired DAT grid.
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -m experiments.synthetic.record_dda_curves \
  experiments/synthetic/results/dda_m09_full --jobs 4

PYTHONPATH=. MPLCONFIGDIR=experiments/.mpl-cache \
  XDG_CACHE_HOME=experiments/.cache \
  python3 -m experiments.synthetic.compare_dda \
  --dda experiments/synthetic/results/dda_m09_full \
  --dsgd experiments/synthetic/results/dda_dsgd_shared_baseline \
  --dat experiments/synthetic/results/dat_sgd_normal \
  --output experiments/synthetic/results/dda_comparison

# Freeze all selected hyperparameters and evaluate five fresh seeds.
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -m experiments.synthetic.validate_dda \
  --dda experiments/synthetic/results/dda_m09_full \
  --dsgd experiments/synthetic/results/dda_dsgd_shared_baseline \
  --dat experiments/synthetic/results/dat_sgd_normal \
  --output experiments/synthetic/results/dda_heldout --jobs 4

# Minibatching/delayed-pipeline control with both accelerations disabled;
# retune B and eta over the same grid on six representative configurations.
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -m experiments.synthetic.dda_run --workers 9 25 100 \
  --noise-variances 1 --heterogeneity-variances 1 \
  --optimization-momentum 0 --gossip-momentum 0 --jobs 2 \
  --output experiments/synthetic/results/dda_no_acceleration

# Separate B=1000 boundary check on the 100-worker ring, all variance settings.
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -m experiments.synthetic.dda_run --workers 100 --topologies ring \
  --block-lengths 1000 --jobs 2 \
  --output experiments/synthetic/results/dda_m09_ring100_boundary

# Freeze B=1000's selected rate and validate on the same fresh seeds.
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -m experiments.synthetic.validate_dda \
  --dda experiments/synthetic/results/dda_m09_ring100_boundary \
  --dsgd experiments/synthetic/results/dda_dsgd_shared_baseline \
  --dat experiments/synthetic/results/dat_sgd_normal \
  --workers 100 --jobs 2 \
  --output experiments/synthetic/results/dda_boundary_heldout

PYTHONPATH=. MPLCONFIGDIR=experiments/.mpl-cache \
  XDG_CACHE_HOME=experiments/.cache \
  python3 -m experiments.synthetic.report_dda_diagnostics \
  --main experiments/synthetic/results/dda_m09_full \
  --control experiments/synthetic/results/dda_no_acceleration \
  --boundary experiments/synthetic/results/dda_m09_ring100_boundary \
  --dat experiments/synthetic/results/dat_sgd_normal \
  --output experiments/synthetic/results/dda_diagnostics
```

Add `--resume` with exactly the original settings to reuse a run. The DDA
configuration records momenta, step scales, source manuscript SHA256 and budget
conventions. NPZ files include primal, dual, query and mixed output states,
divergence rounds and allocated sampling/communication budgets. Selected runs
complete those budgets; failed candidates stop at their saved divergence round. Baseline files
and the manuscript are preserved. The tests compare a complete DDA simulation
against an independent per-worker residual-gradient implementation of the
manuscript loop, check delayed-query compensation, gossip invariance, the
fixed-momentum identity, chronological noise pairing, terminal charging,
divergence isolation and joint B/rate selection.
`final_query_parameters` stores the last sampled query `Q_T`; the unused
terminal `Q_{T+1}` is omitted. The terminal primal and dual updates are zero.
Fresh-seed DDA evaluation uses cached static gossip polynomials for long blocks
to accelerate the offline simulator; it preserves the prescribed micro-round
budget. These operators were checked against the explicit recurrence, including
a complete 100,000-round B=1000 run at M=100; all saved metrics and final states
agree to about 1e-12 absolute error. The main grid uses the explicit recurrence.

The primary convergence plots use every completed macro-block output, rather
than the partially mixed internal gossip copies. Eighteen selected trajectories
were re-recorded at all 200 block endpoints and verified against every original
saved checkpoint and final state. The internal-state plot is retained separately:
its periodic spikes reflect restarting gossip from the unmixed primal state.

The [paired evaluation](results/dda_comparison/REPORT.md) contains the completed
grid, plots and audits; [fresh-seed evaluation](results/dda_heldout/REPORT.md)
freezes parameters before evaluating seeds 3–7. DDA receives a larger tuning
budget than the baseline algorithms. The unaccelerated pipeline control and
longer-block diagnostic are reported separately; the primary grid is retained.
These are synthetic quadratic results, not a neural-network evaluation or a
comparison against time-averaged DSGD.
The [diagnostic report](results/dda_diagnostics/REPORT.md) separates the
unaccelerated minibatch-pipeline control from the adaptive B=1000 check.
The [B=1000 fresh-seed check](results/dda_boundary_heldout/REPORT.md) confirms
the longer-block result without retuning on the evaluation seeds.

### Decade-spaced block-length sweep

The subsequent grid tests `B ∈ {1,10,100,1000,10000}` across the same 40
configurations, seven rates and three tuning seeds. Both momenta remain 0.9.
The grids are alternatives: this grid omits B=500. The
[block-length report](results/dda_decades_comparison/BLOCK_LENGTH_REPORT.md)
retunes the learning rate separately for each B, compares the previous grid,
and plots the tradeoff. The [paired baseline report](results/dda_decades_comparison/REPORT.md)
and [fresh-seed validation](results/dda_decades_heldout/REPORT.md) use the new
grid's selected parameters. Fresh validation covers M=9,25,100 and both graphs
at σ²=ζ²=1; it does not repeat all four variance pairs.

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=experiments/.mpl-cache XDG_CACHE_HOME=experiments/.cache

python3 -m experiments.synthetic.dda_run --block-lengths 1 10 100 1000 10000 \
  --gossip-backend polynomial --jobs 4 \
  --reuse-run experiments/synthetic/results/dda_m09_full \
  --reuse-run experiments/synthetic/results/dda_m09_ring100_boundary \
  --output experiments/synthetic/results/dda_m09_decades
python3 -m experiments.synthetic.record_dda_curves \
  experiments/synthetic/results/dda_m09_decades --jobs 4
python3 -m experiments.synthetic.validate_dda \
  --dda experiments/synthetic/results/dda_m09_decades \
  --dsgd experiments/synthetic/results/dda_dsgd_shared_baseline \
  --dat experiments/synthetic/results/dat_sgd_normal \
  --reuse-run experiments/synthetic/results/dda_heldout \
  --reuse-run experiments/synthetic/results/dda_boundary_heldout \
  --output experiments/synthetic/results/dda_decades_heldout --jobs 4
python3 -m experiments.synthetic.compare_dda \
  --dda experiments/synthetic/results/dda_m09_decades \
  --dsgd experiments/synthetic/results/dda_dsgd_shared_baseline \
  --dat experiments/synthetic/results/dat_sgd_normal \
  --validation ../dda_decades_heldout/REPORT.md \
  --output experiments/synthetic/results/dda_decades_comparison
python3 -m experiments.synthetic.report_dda_blocks \
  --source experiments/synthetic/results/dda_m09_decades \
  --previous experiments/synthetic/results/dda_m09_full \
  --comparison experiments/synthetic/results/dda_decades_comparison \
  --output experiments/synthetic/results/dda_decades_comparison
```

`--gossip-backend polynomial` caches the prescribed fixed-graph recurrence for
long blocks; it changes simulation cost, not the charged communication protocol.
Tests compare explicit and polynomial simulations through B=10000. Resume
requires the original backend; reused files retain their own recorded backend.
The full 100,000-round B=10000 check on the 100-worker ring is saved in
`results/dda_m09_decades/polynomial_verification_b10000.json`; all four final
states agree within 5.3e-12 absolute error.
`--reuse-run` copies only trials whose numerical settings and recording grid
match, records source paths and SHA-256 hashes, and accepts worker/graph/variance/
seed/B subsets. Omit reuse options to recompute the complete grid from scratch.
At B=10000, there are nine optimization updates plus the terminal block, whose
10,000 samples are charged but unused in the output.

### Latest simple block-length grid

The latest requested grid is `B ∈ {1,5,10,50,100,500,1000,5000}`, with the
same 100,000-round budget, two 0.9 momenta, seven rates, 40 configurations and
three tuning seeds (6,720 candidates). All B values divide the budget exactly.
At B=5000 there are 19 updates and 5,000 charged terminal samples. The
[block-length report](results/dda_simple_comparison/BLOCK_LENGTH_REPORT.md)
compares the original grid and reports the best rate separately for each B;
the [paired baseline report](results/dda_simple_comparison/REPORT.md) and
[fresh-seed validation](results/dda_simple_heldout/REPORT.md) use its final
selected parameters. Fresh-seed validation covers six settings at σ²=ζ²=1
using seeds 8–12, which were not evaluated in the previous comparisons.
The completed sweep selects B=500 in 36 configurations and B=1000 in the
four 100-worker ring settings. It beats both baseline algorithms in all 40
tuning configurations; the new-seed check wins against both in all 30 paired
seed/configuration comparisons. The other variance pairs were not repeated
on those new seeds.

The superseded `dda_m09_grid_1_5_20_100_500_2000` run was stopped; only its
completed B=5 files were reused, with exact numerical-setting checks and
recorded source hashes. The commands below do not require that partial run.
Use the exported environment variables from the preceding section.

```sh
python3 -m experiments.synthetic.dda_run --block-lengths 1 5 10 50 100 500 1000 5000 \
  --gossip-backend polynomial --jobs 4 \
  --reuse-run experiments/synthetic/results/dda_m09_full \
  --reuse-run experiments/synthetic/results/dda_m09_decades \
  --output experiments/synthetic/results/dda_m09_simple_grid
python3 -m experiments.synthetic.record_dda_curves \
  experiments/synthetic/results/dda_m09_simple_grid --jobs 4
python3 -m experiments.synthetic.validate_dda \
  --dda experiments/synthetic/results/dda_m09_simple_grid \
  --dsgd experiments/synthetic/results/dda_dsgd_shared_baseline \
  --dat experiments/synthetic/results/dat_sgd_normal \
  --seeds 8 9 10 11 12 \
  --output experiments/synthetic/results/dda_simple_heldout --jobs 4
python3 -m experiments.synthetic.compare_dda \
  --dda experiments/synthetic/results/dda_m09_simple_grid \
  --dsgd experiments/synthetic/results/dda_dsgd_shared_baseline \
  --dat experiments/synthetic/results/dat_sgd_normal \
  --validation ../dda_simple_heldout/REPORT.md \
  --output experiments/synthetic/results/dda_simple_comparison
python3 -m experiments.synthetic.report_dda_blocks \
  --source experiments/synthetic/results/dda_m09_simple_grid \
  --previous experiments/synthetic/results/dda_m09_full \
  --comparison experiments/synthetic/results/dda_simple_comparison \
  --output experiments/synthetic/results/dda_simple_comparison
```


### Dense block-length grid

The sensitivity grid uses B ∈ {1, 2, 4, 5, 10, 16, 20, 25, 50, 100, 200, 250, 400, 500, 625, 1000, 1250, 2000, 2500, 5000} on ring, torus, and the one-peer exponential graph. Archived ring and torus candidates are reused for the lengths already computed. Constant momenta are unchanged. The exponential graph uses the explicit recurrence.

```sh
python3 -m experiments.synthetic.dda_run --block-lengths 2 20 25 200 250 400 625 1250 2000 2500 \
  --topologies ring torus_unique --gossip-backend polynomial --jobs 4 \
  --output experiments/synthetic/results/dda_b_dense_symmetric
python3 -m experiments.synthetic.dda_run \
  --block-lengths 1 2 4 5 10 16 20 25 50 100 200 250 400 500 625 1000 1250 2000 2500 5000 \
  --topologies exponential --gossip-backend explicit --jobs 6 \
  --output experiments/synthetic/results/dda_b_dense_exponential
python3 -m experiments.synthetic.run --algorithm dsgd --initialization normal \
  --topologies exponential --jobs 4 \
  --output experiments/synthetic/results/dsgd_exponential_shared
python3 -m experiments.synthetic.report_b_sensitivity
python3 -m experiments.synthetic.report_algorithm_comparison
```

The same grid with Theorem 1's momenta uses β_g = (1-√(ρ/2))/(1+√(ρ/2)) and m_t = (t-1)/(t+2), θ_t = 2/(t+2). The searched η is still the effective primal step, so the dual step is η/θ_t. For the one-peer graph, ρ is the gap of the symmetric part of the offset-1 matrix.

```sh
python3 -m experiments.synthetic.dda_run --momentum-schedule paper \
  --block-lengths 1 2 4 5 10 16 20 25 50 100 200 250 400 500 625 1000 1250 2000 2500 5000 \
  --topologies ring torus_unique --gossip-backend polynomial --jobs 4 \
  --output experiments/synthetic/results/dda_b_paper_symmetric
python3 -m experiments.synthetic.dda_run --momentum-schedule paper \
  --block-lengths 1 2 4 5 10 16 20 25 50 100 200 250 400 500 625 1000 1250 2000 2500 5000 \
  --topologies exponential --gossip-backend explicit --jobs 6 \
  --output experiments/synthetic/results/dda_b_paper_exponential
python3 -m experiments.synthetic.report_paper_momentum
```

## Comparison with published results

`reference/` contains the downloaded paper, its original vector figures from
the arXiv source archive, and extracted DSGD/DAT-SGD coordinates. `extract_reference.py`
reads those figures using the optional `pymupdf` package; it does not require
or execute the authors' experiment code. The archive contains LaTeX and figures,
not raw experiment logs. Coordinates are recovered from vector polylines and
logarithmic grid lines, rather than estimated from raster pixels.

`compare.py` compares completed baseline results with those published curves.
It writes numerical ratios, overlay plots, and a report. `diagnose_exponential.py`
is a separate DSGD experiment using the static directed exponential graph for
the variance pair `(1, 1)`; it tests a possible explanation for discrepancies
without relabeling or modifying the one-peer baseline.

Static exponential gossip is also available explicitly through the regular
runner, so the same sweep and persistence can be used for the diagnostic:

```sh
python3 -m experiments.synthetic.run --topologies static_exponential --jobs 4 --output experiments/synthetic/results/static_exponential_full
python3 -m experiments.synthetic.compare experiments/synthetic/results/paper experiments/synthetic/reference --diagnostic experiments/synthetic/results/static_exponential_diagnostic --static-results experiments/synthetic/results/static_exponential_full
```

Completed reproduction results and numerical comparisons are in
[`results/paper/comparison/REPORT.md`](results/paper/comparison/REPORT.md).
The default `exponential` topology always remains the one-peer construction.

## Extended reproduction and DAT-SGD runs

The original runs and report remain in `results/paper`. Shared-normal and
independent-normal diagnostics are saved separately; initialization and graph
variants are never silently substituted into that baseline.

The completed shared-initialization DSGD diagnostic searches only rate 0.0001,
already selected in every original full-grid baseline group. The transient
diagnostic searches all seven rates at variance pair (1,1) for M=9,25,100.
Both full DAT-SGD runs search all seven rates, all four variance pairs, five
worker counts, and three seeds on four explicitly labeled topology variants
(1,680 candidates per run). The static topology is an additional diagnostic.

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=experiments/.mpl-cache XDG_CACHE_HOME=experiments/.cache

# Shared point, as in Algorithm 2's initialization.
python3 -m experiments.synthetic.run --initialization normal --topologies ring torus_unique static_exponential --learning-rates 0.0001 --jobs 4 --output experiments/synthetic/results/dsgd_conventions
python3 -m experiments.synthetic.run --algorithm dat_sgd --initialization normal --topologies ring torus_unique exponential static_exponential --jobs 4 --output experiments/synthetic/results/dat_sgd_normal

# Independent worker initial points: explicit experiment diagnostic.
python3 -m experiments.synthetic.run --initialization normal_local --topologies ring torus_unique exponential static_exponential --learning-rates 0.0001 --jobs 2 --output experiments/synthetic/results/dsgd_local_initialization
python3 -m experiments.synthetic.run --algorithm dat_sgd --initialization normal_local --topologies ring torus_unique exponential static_exponential --jobs 4 --output experiments/synthetic/results/dat_sgd_local_initialization

# Separate hypothesis: a plotted pointwise minimum over the learning-rate grid.
python3 -m experiments.synthetic.run --initialization normal --workers 9 25 100 --topologies ring torus_unique static_exponential --noise-variances 1 --heterogeneity-variances 1 --jobs 1 --output experiments/synthetic/results/dsgd_transient_grid

# Check that the distinct-neighbor M=4 torus still selects rate 0.0001.
python3 -m experiments.synthetic.run --initialization normal_local --workers 4 --topologies torus_unique --jobs 1 --output experiments/synthetic/results/dsgd_torus4_grid

# One-peer phase sensitivity: a separately labeled, short noiseless tail.
python3 -m experiments.synthetic.check_phase experiments/synthetic/results/dsgd_local_initialization experiments/synthetic/reference --output experiments/synthetic/results/one_peer_phase

# Optional reference extraction (requires requirements-reference.txt).
python3 -m experiments.synthetic.extract_reference experiments/synthetic/reference/source/figures experiments/synthetic/reference --algorithm dat_sgd

# Numerical comparisons, validation, reports, and plot overlays.
# Dense selected-rate trajectories avoid aliasing DAT-SGD oscillations.
# Each rerun is checked against every original recorded metric and final state.
python3 -m experiments.synthetic.record_selected experiments/synthetic/results/dat_sgd_local_initialization --record-points 3000 --jobs 4
python3 -m experiments.synthetic.compare_algorithms --dsgd experiments/synthetic/results/dsgd_conventions --dat-sgd experiments/synthetic/results/dat_sgd_normal --reference experiments/synthetic/reference --output experiments/synthetic/results/reproduction_shared --transient-grid experiments/synthetic/results/dsgd_transient_grid
python3 -m experiments.synthetic.compare_algorithms --dsgd experiments/synthetic/results/dsgd_local_initialization --dat-sgd experiments/synthetic/results/dat_sgd_local_initialization --reference experiments/synthetic/reference --output experiments/synthetic/results/reproduction --transient-grid experiments/synthetic/results/dsgd_transient_grid
```

For an existing output, add `--resume` to the exact original command. The runner
checks algorithm, initialization, and all sweep settings before reusing trials.
The original zero-initialized DSGD configurations remain resumable after adding
the two new configuration fields.

The combined report is [`results/reproduction/REPORT.md`](results/reproduction/REPORT.md);
the common-initial-point comparison is
[`results/reproduction_shared/REPORT.md`](results/reproduction_shared/REPORT.md).
`compare_algorithms.py` validates full budgets and rate selection against saved
trials, checks published endpoint extraction, and records source checksums.
It also reports fixed-rate DAT-SGD sensitivity from the saved grid: a few
intermediate torus/exponential errors differ substantially at the selected
rate, while a near-tied alternative follows the published transient better.
This diagnostic leaves the selected trajectories and final results unchanged.
`record_selected.py` stores selected-rate reruns for the 9-, 25-, and 100-worker
Appendix E comparisons in `curves_dense/`, without changing the full-grid run.
Dense steps include every original checkpoint and the numerical comparison
checkpoints. Comparisons automatically use these verified dense trajectories
when available; the original grid remains the source for final-rate selection.

## Further seed and graph investigation

These commands use fresh diagnostic directories and preserve all earlier runs.
The additional seeds test rate-selection variability; 20-seed averages are
labeled separately from the paper's three-seed protocol. The same dimensions,
variance definitions, update ordering, and seven-rate grid are retained.

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=experiments/.mpl-cache XDG_CACHE_HOME=experiments/.cache

# Largest DAT-SGD transient discrepancies: original 3 seeds plus 17 new seeds.
python3 -m experiments.synthetic.run --algorithm dat_sgd --initialization normal_local --workers 9 25 --topologies torus_unique exponential static_exponential --noise-variances 1 --heterogeneity-variances 10 --seeds 0 1 2 --jobs 4 --record-points 3000 --output experiments/synthetic/results/dat_sgd_rate_original_dense
python3 -m experiments.synthetic.run --algorithm dat_sgd --initialization normal_local --workers 9 25 --topologies torus_unique exponential static_exponential --noise-variances 1 --heterogeneity-variances 10 --seeds {3..19} --jobs 4 --record-points 3000 --output experiments/synthetic/results/dat_sgd_rate_replicates

# Four-worker ring: all variance pairs and both algorithms.
python3 -m experiments.synthetic.run --initialization normal_local --workers 4 --topologies ring --seeds 0 1 2 --jobs 2 --output experiments/synthetic/results/dsgd_four_worker_original_grid
python3 -m experiments.synthetic.run --initialization normal_local --workers 4 --topologies ring --seeds {3..19} --jobs 2 --output experiments/synthetic/results/dsgd_four_worker_replicates
python3 -m experiments.synthetic.run --algorithm dat_sgd --initialization normal_local --workers 4 --topologies ring --seeds {3..19} --jobs 2 --output experiments/synthetic/results/dat_sgd_four_worker_replicates

# Optional diagnostic dependency; unnecessary for the optimization runner.
python3 -m pip install -r experiments/synthetic/requirements-diagnostics.txt
python3 -m experiments.synthetic.stationary_graphs experiments/synthetic/results/dsgd_local_initialization experiments/synthetic/reference --output experiments/synthetic/results/stationary_graphs

# Validate budgets, reruns, all 3-seed subsets, and generate the report/plots.
python3 -m experiments.synthetic.investigate_reproduction experiments/synthetic/results experiments/synthetic/reference --output experiments/synthetic/results/investigation
```

`stationary_graphs.py` solves a matrix-free periodic affine system for six
explicit exponential-graph hypotheses. Its outputs are deterministic limiting
biases at rate 0.0001, with zero added noise. They establish that the one-peer
gap persists at convergence; they do not replace the stochastic experiment.
Two-peer and full-cycle variants have different communication costs and are
identified explicitly. An optional SciPy test checks the solver against a
dense affine system, including all six hypotheses.

`investigate_reproduction.py` verifies 18 dense original seed batches against
their earlier states/checkpoints, validates every run, and enumerates all 1,140
three-seed subsets per group. Each subset chooses one rate by its mean final
error, never by matching the paper or by choosing a different rate at each
time. `three_seed_subsets.csv` retains every selection; the plotted ranges are
pointwise empirical subset ranges, not formal confidence intervals.

The official ICML PDF is saved as `reference/conference-paper.pdf`. The
synthetic protocol repeats the arXiv settings and provides no further seed or
initialization details. Both versions' Figure 1 data paths were compared.
With the optional reference dependencies installed, reproduce that check with:

```sh
python3 -m experiments.synthetic.check_reference_versions experiments/synthetic/reference/paper.pdf experiments/synthetic/reference/conference-paper.pdf --output experiments/synthetic/reference/conference_reference_check.json
```
