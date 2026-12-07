# Synthetic DSGD and DAT-SGD reproduction

**Verdict: partial reproduction of the stated setup. Numerical agreement improves under explicitly labeled experiment hypotheses.**

Results below distinguish agreement with published final errors from agreement with full convergence curves.

## Explicit conventions

Both runs use shared standard-normal initialization, w₁ ~ N(0, I), independent of data and gradient noise.
This is an assumption motivated by the published initial squared error near 50; the paper does not specify initialization.
The torus_unique variant averages self and each distinct neighbor once. For M≥9 it is identical to the original torus operator;
for M=4 it uses weights 1/3, 1/3, 1/3 rather than 1/5, 2/5, 2/5.
The paper says one-peer exponential; static_exponential is a separately labeled diagnostic motivated by an earlier commented draft.
No time/error-axis rescaling or pointwise learning-rate selection is used in the main comparisons.

The original zero-initialized, one-peer baseline remains unchanged in `../paper/`; its discrepancies are still documented there.

## Final errors against Figure 1

| Algorithm | Topology variant | Points | Median relative difference | Maximum relative difference | Within 20% | Within factor 2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DSGD | ring | 20 | 16.8% | 57.7% | 12 | 20 |
| DSGD | torus_unique | 20 | 9.4% | 14.8% | 20 | 20 |
| DSGD | static_exponential | 20 | 11.4% | 19.3% | 20 | 20 |
| DAT-SGD | ring | 20 | 158.5% | 1137.1% | 2 | 6 |
| DAT-SGD | torus_unique | 20 | 108.8% | 310.8% | 2 | 8 |
| DAT-SGD | exponential | 20 | 132.2% | 331.4% | 2 | 7 |
| DAT-SGD | static_exponential | 20 | 127.6% | 321.0% | 2 | 7 |

These thresholds describe numerical agreement; they are not statistical acceptance tests. Published seed-level logs are unavailable.

![DSGD final errors](dsgd_final_overlay.png)

![DAT-SGD final errors](dat_sgd_final_overlay.png)

## Algorithm and run verification

DAT-SGD implements Algorithm 2 with αₜ = 1: gᵢₜ is evaluated at xᵢₜ, w receives the SGD update,
the local query is ((t−1)xᵢₜ + wᵢₜ₊½)/t, and both local states are mixed by the same Pₜ.
All DAT-SGD errors and rate selection use the query x, rather than the latent state w.
Both states are saved in the NPZ output. There is no momentum, clipping, or stepsize schedule.
The shared updater is objective-independent and can be reused by a future image-classification adapter.

DSGD diagnostic: 60 configurations, 180 seed batches, 180 individual candidates; 180 stable candidates completed the full budget and 0 unstable candidates were stopped.
DAT-SGD: 80 configurations, 240 seed batches, 1680 individual candidates; 1680 stable candidates completed the full budget and 0 unstable candidates were stopped.

DSGD diagnostics reuse the original sweep's selected rate 0.0001; DAT-SGD searches all seven paper rates independently.
A separate full-grid DSGD check for the distinct-neighbor M=4 torus confirms that 0.0001 remains best for every variance pair.
All runs use dimension 50, 100,000 updates, all four variance pairs, and seeds 0, 1, 2.
Data, gradient-noise streams, and initialization are identical across algorithms for the paired variants.
`algorithm_improvement.csv` reports DSGD/DAT-SGD final-error ratios for those variants, along with the published ratios.
NPZ endpoints, selected-rate minima across seeds, trial counts, paired optima/initializations, and original-vector reference endpoint consistency are checked automatically.

## DAT-SGD scaling with worker count

| Topology | σ² | ζ² | Measured best M | Published best M | Measured error at M=100 / M=4 | Published ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ring | 1 | 1 | 9 | 25 | 49.8 | 4.29 |
| ring | 1 | 10 | 9 | 25 | 73.3 | 31.5 |
| ring | 10 | 1 | 25 | 25 | 10.7 | 1.44 |
| ring | 10 | 10 | 25 | 25 | 14.8 | 8.37 |
| torus_unique | 1 | 1 | 100 | 100 | 0.068 | 0.0266 |
| torus_unique | 1 | 10 | 100 | 100 | 0.102 | 0.036 |
| torus_unique | 10 | 1 | 100 | 100 | 0.0746 | 0.0326 |
| torus_unique | 10 | 10 | 100 | 100 | 0.0703 | 0.0276 |
| exponential | 1 | 1 | 100 | 100 | 0.0812 | 0.0295 |
| exponential | 1 | 10 | 100 | 100 | 0.08 | 0.0249 |
| exponential | 10 | 1 | 100 | 100 | 0.084 | 0.0324 |
| exponential | 10 | 10 | 100 | 100 | 0.0772 | 0.0272 |
| static_exponential | 1 | 1 | 100 | 100 | 0.0842 | 0.0295 |
| static_exponential | 1 | 10 | 100 | 100 | 0.0824 | 0.0249 |
| static_exponential | 10 | 1 | 100 | 100 | 0.0821 | 0.0324 |
| static_exponential | 10 | 10 | 100 | 100 | 0.0754 | 0.0272 |

These are numerical error ratios across worker counts; simulations do not measure distributed wall-clock speed-up.

## Convergence curves

`*_curve_checkpoints.csv` reports initialization and 100, 1,000, 10,000, and 100,000 updates.
The reference paths can be simplified by PDF export, so interpolated interior values approximate plotted curves, not raw logs.
Where available, overlays use densely recorded selected-rate reruns verified against every original recorded checkpoint and final state.
Initialization is displayed at x=1 on logarithmic plots but remains step 0 in the saved numerical data.

| Algorithm | Topology | At initialization | At 100 | At 1,000 | At 10,000 | At 100,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DSGD | ring | 1.05× | 15.41× | 2.43× | 1.16× | 1.17× |
| DSGD | torus_unique | 1.05× | 17.16× | 8.95× | 1.01× | 1.01× |
| DSGD | static_exponential | 1.05× | 17.19× | 17.98× | 1.12× | 1.15× |
| DAT-SGD | ring | 1.05× | 3.58× | 4.61× | 4.85× | 3.61× |
| DAT-SGD | torus_unique | 1.05× | 2.80× | 3.82× | 3.41× | 2.63× |
| DAT-SGD | exponential | 1.05× | 3.87× | 3.53× | 3.50× | 2.76× |
| DAT-SGD | static_exponential | 1.05× | 2.86× | 2.99× | 3.31× | 2.79× |

Table entries are median factor differences over 12 published curves, not speed-up factors.

![dsgd ring curves](dsgd_curves_ring.png)

![dsgd torus_unique curves](dsgd_curves_torus_unique.png)

![dsgd static_exponential curves](dsgd_curves_static_exponential.png)

![dat_sgd ring curves](dat_sgd_curves_ring.png)

![dat_sgd torus_unique curves](dat_sgd_curves_torus_unique.png)

![dat_sgd exponential curves](dat_sgd_curves_exponential.png)

![dat_sgd static_exponential curves](dat_sgd_curves_static_exponential.png)

## DSGD transient diagnostic

A separate seven-rate sweep at σ² = ζ² = 1 tests whether the published transient resembles a minimum over rates at each checkpoint.
The dotted envelope in this plot is a diagnostic, not one implementable run and not substituted for the final-selected trajectory.
The grid-minimum diagnostic does not consistently explain the published transient across checkpoints.
Independent worker initialization is a stronger numerical explanation for the ring and torus transients in the separate diagnostic runs.

![DSGD transient diagnostic](dsgd_transient_diagnostic.png)

| Updates | Final-selected median factor difference | Grid-minimum median factor difference |
| ---: | ---: | ---: |
| 100 | 19.55× | 65.16× |
| 1000 | 9.67× | 3.13× |
| 10000 | 1.06× | 1.06× |
| 100000 | 1.06× | 1.06× |

## Sources and saved evidence

The [paper](https://arxiv.org/pdf/2506.00961), Algorithm 2 and Section 5.1, specify the update and synthetic protocol.
Reference coordinates come from the original vector PDFs in the [arXiv source archive](https://arxiv.org/src/2506.00961).
Dashed colored paths are DSGD; solid colored paths are DAT-SGD. Figure 1 points are checked against Appendix E endpoints.
`comparison.json` contains all statistics and configurations; `validation.json` records run completeness and implementation/reference checksums.
See `../../README.md` for the exact rerun commands, remaining assumptions, and tests.
