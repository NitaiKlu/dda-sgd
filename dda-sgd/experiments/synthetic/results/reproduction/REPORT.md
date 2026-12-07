# Synthetic DSGD and DAT-SGD reproduction

**Verdict: partial reproduction of the stated setup. Numerical agreement improves under explicitly labeled experiment hypotheses.**

Results below distinguish agreement with published final errors from agreement with full convergence curves.

## Explicit conventions

Both runs use independent standard-normal worker initialization, w₁ⁱ ~ N(0, I), independent of data and gradient noise.
This is an explicit diagnostic convention motivated by the published initial error near 50 and the DSGD transients.
Algorithm 2 specifies a common initial point; the synthetic experiment section does not state its initialization.
Independent initialization is therefore a hypothesis about the experiment implementation, not literal compliance with that pseudocode input.

For a fixed problem, both standard-normal conventions have expected initial mean local error d + ||x*||².
Their expected network-average model errors differ: d + ||x*||² for a shared point, versus d/M + ||x*||² for independent worker points.
Gossip can rapidly remove the latter's initial disagreement. This explains why identical starting local-error magnitudes can have very different transients.
It also means that worker-count trends can partly reflect a decreasing initial network-average error. The separately saved shared-initialization control helps assess this effect.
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
| DSGD | exponential | 20 | 656.7% | 760.6% | 0 | 4 |
| DSGD | static_exponential | 20 | 11.4% | 19.3% | 20 | 20 |
| DAT-SGD | ring | 20 | 9.9% | 27.3% | 13 | 20 |
| DAT-SGD | torus_unique | 20 | 12.3% | 28.0% | 15 | 20 |
| DAT-SGD | exponential | 20 | 11.8% | 27.8% | 15 | 20 |
| DAT-SGD | static_exponential | 20 | 11.5% | 28.1% | 15 | 20 |

These thresholds describe numerical agreement; they are not statistical acceptance tests. Published seed-level logs are unavailable.

![DSGD final errors](dsgd_final_overlay.png)

![DAT-SGD final errors](dat_sgd_final_overlay.png)

## Algorithm and run verification

DAT-SGD implements Algorithm 2 with αₜ = 1: gᵢₜ is evaluated at xᵢₜ, w receives the SGD update,
the local query is ((t−1)xᵢₜ + wᵢₜ₊½)/t, and both local states are mixed by the same Pₜ.
All DAT-SGD errors and rate selection use the query x, rather than the latent state w.
Both states are saved in the NPZ output. There is no momentum, clipping, or stepsize schedule.
The shared updater is objective-independent and can be reused by a future image-classification adapter.

DSGD diagnostic: 80 configurations, 240 seed batches, 240 individual candidates; 240 stable candidates completed the full budget and 0 unstable candidates were stopped.
DAT-SGD: 80 configurations, 240 seed batches, 1680 individual candidates; 1680 stable candidates completed the full budget and 0 unstable candidates were stopped.
144 selected-rate seed trajectories were rerun with 3000 requested logarithmic recording points plus every original checkpoint; all four metrics and both final states were verified against the original grid trials.

DSGD diagnostics reuse the original sweep's selected rate 0.0001; DAT-SGD searches all seven paper rates independently.
A separate full-grid DSGD check for the distinct-neighbor M=4 torus confirms that 0.0001 remains best for every variance pair.
All runs use dimension 50, 100,000 updates, all four variance pairs, and seeds 0, 1, 2.
Data, gradient-noise streams, and initialization are identical across algorithms for the paired variants.
`algorithm_improvement.csv` reports DSGD/DAT-SGD final-error ratios for those variants, along with the published ratios.
NPZ endpoints, selected-rate minima across seeds, trial counts, paired optima/initializations, and original-vector reference endpoint consistency are checked automatically.

## DAT-SGD scaling with worker count

| Topology | σ² | ζ² | Measured best M | Published best M | Measured error at M=100 / M=4 | Published ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ring | 1 | 1 | 25 | 25 | 5.18 | 4.29 |
| ring | 1 | 10 | 25 | 25 | 32.6 | 31.5 |
| ring | 10 | 1 | 25 | 25 | 1.66 | 1.44 |
| ring | 10 | 10 | 25 | 25 | 10.4 | 8.37 |
| torus_unique | 1 | 1 | 100 | 100 | 0.04 | 0.0266 |
| torus_unique | 1 | 10 | 100 | 100 | 0.0442 | 0.036 |
| torus_unique | 10 | 1 | 100 | 100 | 0.0426 | 0.0326 |
| torus_unique | 10 | 10 | 100 | 100 | 0.0397 | 0.0276 |
| exponential | 1 | 1 | 100 | 100 | 0.039 | 0.0295 |
| exponential | 1 | 10 | 100 | 100 | 0.033 | 0.0249 |
| exponential | 10 | 1 | 100 | 100 | 0.0424 | 0.0324 |
| exponential | 10 | 10 | 100 | 100 | 0.0395 | 0.0272 |
| static_exponential | 1 | 1 | 100 | 100 | 0.0396 | 0.0295 |
| static_exponential | 1 | 10 | 100 | 100 | 0.0335 | 0.0249 |
| static_exponential | 10 | 1 | 100 | 100 | 0.0421 | 0.0324 |
| static_exponential | 10 | 10 | 100 | 100 | 0.0391 | 0.0272 |

These are numerical error ratios across worker counts; simulations do not measure distributed wall-clock speed-up.

## Convergence curves

`*_curve_checkpoints.csv` reports initialization and 100, 1,000, 10,000, and 100,000 updates.
The reference paths can be simplified by PDF export, so interpolated interior values approximate plotted curves, not raw logs.
Where available, overlays use densely recorded selected-rate reruns verified against every original recorded checkpoint and final state.
Initialization is displayed at x=1 on logarithmic plots but remains step 0 in the saved numerical data.

| Algorithm | Topology | At initialization | At 100 | At 1,000 | At 10,000 | At 100,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DSGD | ring | 1.01× | 1.07× | 1.14× | 1.16× | 1.17× |
| DSGD | torus_unique | 1.01× | 1.09× | 1.03× | 1.01× | 1.01× |
| DSGD | exponential | 1.01× | 1.15× | 2.06× | 8.24× | 7.57× |
| DSGD | static_exponential | 1.01× | 1.16× | 1.16× | 1.12× | 1.15× |
| DAT-SGD | ring | 1.01× | 1.08× | 1.15× | 1.06× | 1.07× |
| DAT-SGD | torus_unique | 1.01× | 1.09× | 1.14× | 1.17× | 1.13× |
| DAT-SGD | exponential | 1.01× | 1.32× | 1.24× | 1.21× | 1.10× |
| DAT-SGD | static_exponential | 1.01× | 1.17× | 1.23× | 1.21× | 1.09× |

Table entries are median factor differences over 12 published curves, not speed-up factors.

![dsgd ring curves](dsgd_curves_ring.png)

![dsgd torus_unique curves](dsgd_curves_torus_unique.png)

![dsgd exponential curves](dsgd_curves_exponential.png)

![dsgd static_exponential curves](dsgd_curves_static_exponential.png)

![dat_sgd ring curves](dat_sgd_curves_ring.png)

![dat_sgd torus_unique curves](dat_sgd_curves_torus_unique.png)

![dat_sgd exponential curves](dat_sgd_curves_exponential.png)

![dat_sgd static_exponential curves](dat_sgd_curves_static_exponential.png)

## DAT-SGD transient rate sensitivity

Close final errors do not imply agreement at every intermediate update. At σ²=1, ζ²=10 and M=9,25,
some torus/exponential transients differ by up to 17.5×. Our selected rate is 0.001 in these configurations.
The already completed grid also contains fixed-rate 0.005 trajectories that track those published transients much more closely;
their mean final errors are only 2–5% higher than our selected 0.001 results.
This suggests sensitivity to near-tied rate selection under different seeds, but does not establish the authors' rates or selection procedure.
The main overlays and final results retain the rate selected by mean final error. No curve-fitting selection is substituted.
`dat_sgd_rate_sensitivity.csv` saves both fixed candidates and their checkpoint ratios, interpolated from the original grid logs.

| Topology | M | Rate | Final error | Measured / paper at 1,000 | Measured / paper at 100,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| torus_unique | 9 | 0.001 | 4.933e-06 | 17.41 | 1.00 |
| torus_unique | 9 | 0.005 | 5.112e-06 | 1.51 | 1.03 |
| torus_unique | 25 | 0.001 | 1.472e-06 | 11.15 | 0.88 |
| torus_unique | 25 | 0.005 | 1.501e-06 | 0.83 | 0.90 |
| exponential | 9 | 0.001 | 4.958e-06 | 17.27 | 1.00 |
| exponential | 9 | 0.005 | 5.184e-06 | 1.66 | 1.05 |
| exponential | 25 | 0.001 | 1.478e-06 | 11.52 | 0.88 |
| exponential | 25 | 0.005 | 1.535e-06 | 0.99 | 0.91 |
| static_exponential | 9 | 0.001 | 4.895e-06 | 17.15 | 0.99 |
| static_exponential | 9 | 0.005 | 5.118e-06 | 1.46 | 1.03 |
| static_exponential | 25 | 0.001 | 1.466e-06 | 11.44 | 0.87 |
| static_exponential | 25 | 0.005 | 1.505e-06 | 0.74 | 0.89 |

## One-peer clock-phase check

A separate diagnostic continues saved DSGD final states for one complete graph cycle, using exact gradients with zero added noise in this short tail.
It covers all five worker counts and the original three seeds at σ² = ζ² = 1.
The main stochastic baseline still uses its original 100,000-update endpoint. This tail is reported separately in `../one_peer_phase/`.
Even the minimum error over these phases remains roughly 7–8× the published value for M≥9, supporting a topology mismatch over a clock-indexing explanation.

| M | Original error / paper | Minimum over tail / paper | Maximum over tail / paper |
| ---: | ---: | ---: | ---: |
| 4 | 1.63 | 1.42 | 1.63 |
| 9 | 7.41 | 7.34 | 12.65 |
| 25 | 7.95 | 7.95 | 10.57 |
| 49 | 8.42 | 7.71 | 9.47 |
| 100 | 8.36 | 7.82 | 8.49 |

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
