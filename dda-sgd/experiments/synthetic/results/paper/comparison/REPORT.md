# DSGD reproduction check

**Verdict: partial reproduction. The stated one-peer setup does not reproduce all published results.**

The complete baseline sweep ran all 60 configurations: 5 worker counts × 3 topologies × 4 variance pairs,
with 3 seeds and all 7 learning rates (1,260 individual trials). Dimension 50; float64; a 100,000-update budget per trial.
All 900 non-divergent trials completed 100,000 updates. The 360 unstable trials (rates 0.05 and 0.1) were marked divergent and stopped early.
All selected rates were 0.0001. Values below compare selected-rate means over the same three seeds.

## Final errors against Figure 1

| Topology | Points within factor 2 | Median factor difference | Measured/published ratio range |
| --- | ---: | ---: | ---: |
| ring | 20/20 | 1.168 | 0.570–1.577 |
| torus | 17/20 | 1.103 | 0.389–1.103 |
| exponential | 4/20 | 7.567 | 1.375–8.606 |

Factor 2 is a descriptive comparison threshold, not a statistical acceptance test. The publication does not provide raw seed-level logs,
so the plotted means cannot establish a formal statistical match. See `final_error_comparison.csv` for every point.

Ring and torus reproduce the deterioration with increasing worker count. The 2×2 torus is a notable numerical outlier;
its directional-neighbor weights are unspecified in the paper. Ring/torus agree much more closely for M≥9.

The one-peer exponential implementation has a substantially higher steady error than the published exponential curve for M≥9.
This cannot be described as a complete quantitative reproduction.

![Final errors](final_error_overlay.png)

## Convergence curves against Appendix E

Published DSGD curves start at squared error approximately 50, while the zero-initialized baseline starts near 1.
The paper does not specify initialization. Both the initial magnitude and transient curves differ; the full convergence curves are not reproduced.
The report makes no rescaling of error or iteration axes to hide this difference.
`curve_checkpoint_comparison.csv` includes initialization and 100, 1,000, 10,000, and 100,000 updates for 36 curves.

![Ring curves](curves_overlay_ring.png)

![Torus curves](curves_overlay_torus.png)

![Exponential curves](curves_overlay_exponential.png)

## Separate static-graph diagnostic

The published text and Appendix E call the graph **one-peer exponential**. A commented earlier draft in `main.tex`, line 1222, calls it **static exponential**.
A separate diagnostic uses the standard directed static exponential graph: equal weights over self and incoming peers at offsets 1, 2, 4, … .
It uses the same generated problems and noise streams, all 7 learning rates, 3 seeds, and 100,000 updates, but only the variance pair (1, 1).
It is not silently substituted into the baseline. Its closeness to the published results supports a topology mismatch as a hypothesis;
it does not prove which graph the authors actually ran.

| M | Published exponential | One-peer baseline | Static diagnostic | Static/published |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 5.49572e-06 | 8.94703e-06 | 4.54472e-06 | 0.827 |
| 9 | 5.91892e-06 | 4.38802e-05 | 6.7923e-06 | 1.148 |
| 25 | 9.89787e-06 | 7.8701e-05 | 1.03584e-05 | 1.047 |
| 49 | 1.28577e-05 | 0.000108237 | 1.21077e-05 | 0.942 |
| 100 | 1.59499e-05 | 0.000133324 | 1.69388e-05 | 1.062 |

![Static diagnostic](static_exponential_diagnostic.png)

## Static graph: all four variance pairs

The static diagnostic was extended to all 20 configurations, with three seeds and all seven rates (420 individual trials).
Across the 20 published exponential points, median absolute relative difference is 11.4%,
maximum absolute relative difference is 19.3%, and measured/published ratios range from 0.807 to 1.167.
This is strong numerical evidence that static exponential gossip explains the published final-error curve; the exact authors' graph is still unverified.
It does not resolve the initialization or convergence-curve discrepancy.

![All static variance pairs](static_all_variances_overlay.png)

## Reference extraction and provenance

Reference figures are the original vector PDFs bundled in the [arXiv source archive](https://arxiv.org/src/2506.00961).
The [paper](https://arxiv.org/pdf/2506.00961), Section 5.1 / Figure 1 and Appendix E / Figures 4–6, defines the comparison.
`extract_reference.py` reads polyline coordinates and logarithmic grid lines; it does not estimate values by looking at raster images.
As an independent consistency check, the 36 Appendix E endpoints agree with Figure 1 within 5.1e-06 relative error.
The PDFs may simplify line segments, so intermediate points are approximations to the plotted trajectories rather than the original raw data.

## Re-run

```sh
export PYTHONPATH="$PWD/_local${PYTHONPATH:+:$PYTHONPATH}"
python3 -m experiments.synthetic.run --jobs 4 --resume --output _local/experiments/synthetic/results/paper
python3 -m experiments.synthetic.compare _local/experiments/synthetic/results/paper _local/experiments/synthetic/reference --diagnostic _local/experiments/synthetic/results/static_exponential_diagnostic
```

All assumptions remain documented in `synthetic/README.md`. The paper's raw experiment code and exact seeds were not found in its source archive.
