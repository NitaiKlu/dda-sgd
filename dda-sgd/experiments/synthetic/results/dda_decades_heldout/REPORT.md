# Frozen-parameter evaluation on fresh seeds

Seeds [3, 4, 5, 6, 7] were not used to select any learning rate or block length. Dimension 50, σ²=ζ²=1, shared initialization, 100,000 gradient/gossip rounds per worker. This is a targeted 6-configuration validation, not a repeat of all four variance settings.

| Workers | Graph | B | DDA mean error | DSGD / DDA | DAT / DDA | DDA wins vs DSGD | DDA wins vs DAT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9 | ring | 100 | 5.2146e-06 | 52.7 | 1.22 | 5/5 | 2/5 |
| 9 | torus_unique | 100 | 1.1652e-08 | 742 | 583 | 5/5 | 5/5 |
| 25 | ring | 1000 | 8.1631e-06 | 759 | 0.786 | 5/5 | 1/5 |
| 25 | torus_unique | 100 | 1.3055e-08 | 4.66e+03 | 225 | 5/5 | 5/5 |
| 100 | ring | 1000 | 8.2322e-05 | 497 | 6.96 | 5/5 | 5/5 |
| 100 | torus_unique | 1000 | 5.5941e-06 | 61.4 | 0.144 | 5/5 | 0/5 |

Ratios compare means across the fresh seeds. All per-seed errors and frozen hyperparameters are in [candidates.csv](candidates.csv); means and sample standard deviations are in [summary.csv](summary.csv). Every final error was recomputed from the saved output and every optimum and initial point was checked against its freshly sampled paired problem.
