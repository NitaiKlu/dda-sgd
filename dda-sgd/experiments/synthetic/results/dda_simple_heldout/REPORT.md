# Frozen-parameter evaluation on fresh seeds

Seeds [8, 9, 10, 11, 12] were not used to select any learning rate or block length. Dimension 50, σ²=ζ²=1, shared initialization, 100,000 gradient/gossip rounds per worker. This is a targeted 6-configuration validation, not a repeat of all four variance settings.

| Workers | Graph | B | DDA mean error | DSGD / DDA | DAT / DDA | DDA wins vs DSGD | DDA wins vs DAT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9 | ring | 500 | 1.0677e-08 | 3.09e+04 | 501 | 5/5 | 5/5 |
| 9 | torus_unique | 500 | 1.0677e-08 | 1.02e+03 | 549 | 5/5 | 5/5 |
| 25 | ring | 500 | 3.9556e-09 | 1.43e+06 | 1.62e+03 | 5/5 | 5/5 |
| 25 | torus_unique | 500 | 3.9556e-09 | 1.45e+04 | 868 | 5/5 | 5/5 |
| 100 | ring | 1000 | 7.8819e-05 | 490 | 7.84 | 5/5 | 5/5 |
| 100 | torus_unique | 500 | 1.0935e-09 | 3.14e+05 | 817 | 5/5 | 5/5 |

Ratios compare means across the fresh seeds. All per-seed errors and frozen hyperparameters are in [candidates.csv](candidates.csv); means and sample standard deviations are in [summary.csv](summary.csv). Every final error was recomputed from the saved output and every optimum and initial point was checked against its freshly sampled paired problem.
