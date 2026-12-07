# Frozen-parameter evaluation on fresh seeds

Seeds [3, 4, 5, 6, 7] were not used to select any learning rate or block length. Dimension 50, σ²=ζ²=1, shared initialization, 100,000 gradient/gossip rounds per worker. This is a targeted 1-configuration validation, not a repeat of all four variance settings.

| Workers | Graph | B | DDA mean error | DSGD / DDA | DAT / DDA | DDA wins vs DSGD | DDA wins vs DAT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | ring | 1000 | 8.2322e-05 | 497 | 6.96 | 5/5 | 5/5 |

Ratios compare means across the fresh seeds. All per-seed errors and frozen hyperparameters are in [candidates.csv](candidates.csv); means and sample standard deviations are in [summary.csv](summary.csv). Every final error was recomputed from the saved output and every optimum and initial point was checked against its freshly sampled paired problem.
