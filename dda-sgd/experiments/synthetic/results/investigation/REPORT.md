# Further synthetic reproduction investigation

The additional runs explain the largest DAT-SGD transient gaps. The DSGD one-peer exponential mismatch persists in the noiseless periodic limit.

## DAT-SGD learning-rate replication

17 additional independent seeds (3–19) were run for σ²=1, ζ²=10, M=9,25, on torus, one-peer exponential, and static exponential.
All seven paper learning rates completed 100,000 updates. Original seeds 0–2 were rerun with dense full-grid logging and verified against the existing trials.
The combined 20-seed mean selects a single final-error-minimizing rate per configuration. This larger sample is a diagnostic, not the paper's three-seed protocol.
Every one of the 1,140 possible three-seed subsets is also evaluated, selecting one rate by final mean error per subset. No favorable seed subset is chosen for presentation.
The shaded ranges are pointwise ranges over correlated subsets of the observed 20 seeds; they are not formal confidence intervals for the authors' results.

| Graph variant | M | Original rate | 20-seed rate | 20-seed final error / paper | 3-seed subsets selecting 0.005 |
| --- | ---: | ---: | ---: | ---: | ---: |
| torus_unique | 9 | 0.001 | 0.005 | 0.931 | 61.9% |
| torus_unique | 25 | 0.001 | 0.005 | 0.964 | 91.1% |
| exponential | 9 | 0.001 | 0.005 | 0.950 | 60.3% |
| exponential | 25 | 0.001 | 0.005 | 0.974 | 90.1% |
| static_exponential | 9 | 0.001 | 0.005 | 0.927 | 62.3% |
| static_exponential | 25 | 0.001 | 0.005 | 0.950 | 91.0% |

Across the investigated configurations at 100, 1,000, and 10,000 updates, the maximum factor difference falls from 17.46× to 1.45×.
This supports seed-sensitive rate selection as an explanation of those transient gaps, without establishing the authors' exact seeds or chosen rates.

![DAT-SGD replicated curves](dat_sgd_replicated_curves.png)

## Four-worker replication

Both algorithms were run with 17 additional independent seeds on the four-worker ring, for all four variance pairs and the full learning-rate grid.
The following table compares the 20-seed selected endpoint and the central 95% range of all three-seed subset endpoints.

| Algorithm | σ² | ζ² | 20-seed error / paper | Paper within central 95% subset range |
| --- | ---: | ---: | ---: | --- |
| DSGD | 1 | 1 | 1.839 | False |
| DSGD | 1 | 10 | 0.649 | False |
| DSGD | 10 | 1 | 0.765 | False |
| DSGD | 10 | 10 | 0.665 | False |
| DAT-SGD | 1 | 1 | 0.932 | True |
| DAT-SGD | 1 | 10 | 0.954 | True |
| DAT-SGD | 10 | 1 | 0.843 | True |
| DAT-SGD | 10 | 10 | 0.749 | False |

Published points outside the empirical subset range remain unexplained; extra seeds do not establish a complete reproduction.

![Four-worker replication](four_worker_replication.png)

## DSGD graph discrimination

For the original three data seeds at σ²=ζ²=1 and rate 0.0001, a matrix-free linear solve finds DSGD's noiseless periodic limit.
It uses the same unnormalized least-squares objectives and local-error metric. Each periodic fixed-point residual is checked; a test compares the solver with an independent dense affine-system solution.
The values below are limiting deterministic bias / published noisy final error. They do not replace the 100,000-update stochastic experiments.

| Graph hypothesis | M=4 | M=9 | M=25 | M=49 | M=100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| one_peer | 1.595 | 7.357 | 7.948 | 8.418 | 8.357 |
| one_peer_floor | 1.595 | 6.734 | 7.576 | 7.603 | 7.505 |
| one_peer_bidirectional | 0.720 | 1.393 | 1.926 | 2.837 | 2.780 |
| static_directed | 0.759 | 1.117 | 1.043 | 0.941 | 1.062 |
| static_symmetric | 0.000 | 0.232 | 0.452 | 0.540 | 0.728 |
| cycle_gossip | 0.000 | 0.051 | 0.030 | 0.011 | 0.005 |

Definitions: one_peer is the original half-self/half-peer, ceil(log₂ M) schedule. one_peer_floor omits the largest offset for non-powers of two.
one_peer_bidirectional mixes self and both ±offset peers equally, communicating with two peers. static_directed is the original self-plus-positive-powers-of-two diagnostic.
static_symmetric averages self and all distinct ±powers-of-two neighbors. cycle_gossip performs a complete one-peer cycle after each gradient, using ceil(log₂ M) communication rounds per gradient.
Cycle-averaging the one-peer limiting local states still leaves roughly 4.7–5.7× the paper's error for M≥9; it does not explain the discrepancy.
The static directed graph remains the closest of these hypotheses overall. The one-peer discrepancy is dominated by deterministic disagreement, not noise or a short training budget.

## What remains unresolved

Independent worker initialization still explains the curves much better than the common point in Algorithm 2. The existing shared-point control is retained.
The static exponential hypothesis has supporting numerical evidence and an earlier commented draft in the arXiv source, but the published experiment text names one-peer exponential.
No author experiment code was found on the [arXiv page](https://arxiv.org/abs/2506.00961), [conference page](https://proceedings.mlr.press/v267/eisen25a.html), or the checked author pages.
The official conference PDF was downloaded and inspected: its synthetic protocol repeats the arXiv settings and does not specify initialization, seeds, or the missing graph weights.
All 24 Figure 1 data polylines have identical coordinates in the arXiv and official conference PDFs; a version change does not explain the four-worker reference points.
OpenReview's public page/API could not be read in this environment (verification challenge / HTTP 403); it was not used as evidence of code availability.

## Saved evidence

`investigation.json` records complete configurations, budgets, statistics, and implementation hashes. CSVs contain seed-subset selections and curve checkpoints.
Additional runs contain 1876 candidates: 1716 completed all 100,000 updates; 160 unstable DSGD candidates were stopped and excluded from selection.
`../stationary_graphs/` contains every per-seed periodic limit and graph hypothesis. All original runs and reports are preserved.
See `../../README.md` for exact commands and the optional SciPy dependency.
