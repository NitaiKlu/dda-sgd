# Frozen-parameter evaluation on fresh seeds

Seeds [3, 4, 5, 6, 7] were not used to select any learning rate or block length. Dimension 50, σ²=ζ²=1, shared initialization, 100,000 gradient/gossip rounds per worker. This is a targeted 6-configuration validation, not a repeat of all four variance settings.

| Workers | Graph | B | DDA mean error | DSGD / DDA | DAT / DDA | DDA wins vs DSGD | DDA wins vs DAT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9 | ring | 500 | 1.1544e-08 | 2.38e+04 | 550 | 5/5 | 5/5 |
| 9 | torus_unique | 500 | 1.1544e-08 | 749 | 588 | 5/5 | 5/5 |
| 25 | ring | 500 | 5.1739e-09 | 1.2e+06 | 1.24e+03 | 5/5 | 5/5 |
| 25 | torus_unique | 500 | 5.1739e-09 | 1.18e+04 | 569 | 5/5 | 5/5 |
| 100 | ring | 500 | 0.0034953 | 11.7 | 0.164 | 5/5 | 0/5 |
| 100 | torus_unique | 500 | 9.5117e-10 | 3.61e+05 | 845 | 5/5 | 5/5 |

Ratios compare means across the fresh seeds. All per-seed errors and frozen hyperparameters are in [candidates.csv](candidates.csv); means and sample standard deviations are in [summary.csv](summary.csv). Every final error was recomputed from the saved output and every optimum and initial point was checked against its freshly sampled paired problem.
