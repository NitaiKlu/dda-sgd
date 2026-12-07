# Algorithm comparison at the matched tuning budget

DDA-SGD on ring and torus uses the block length already selected from B ∈ {1, 5, 10, 50, 100, 500, 1000, 5000}. On the exponential graph the same eight lengths are searched. The dense 20-point grid is reported separately as `dda_dense_error` and is not the curve in the figure. Each baseline selects one learning rate from the same seven rates. DSGD returns its last iterate, DAT-SGD its averaged query, and DDA-SGD its mixed primal.

## σ² = ζ² = 1

| Workers | Graph | DDA B | DDA error | DSGD error | DAT error | DSGD / DDA | DAT / DDA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | ring | 500 | 3.11e-08 | 4.841e-06 | 1.337e-05 | 156 | 430 |
| 9 | ring | 500 | 9.521e-09 | 0.0003018 | 6.412e-06 | 3.17e+04 | 673 |
| 25 | ring | 500 | 4.257e-09 | 0.006101 | 6.759e-06 | 1.43e+06 | 1.59e+03 |
| 49 | ring | 500 | 2.144e-09 | 0.01894 | 3.036e-05 | 8.83e+06 | 1.42e+04 |
| 100 | ring | 1000 | 9.152e-05 | 0.0427 | 0.0006664 | 467 | 7.28 |
| 4 | torus_unique | 500 | 3.11e-08 | 5.796e-06 | 1.338e-05 | 186 | 430 |
| 9 | torus_unique | 500 | 9.521e-09 | 9.436e-06 | 6.991e-06 | 991 | 734 |
| 25 | torus_unique | 500 | 4.257e-09 | 5.592e-05 | 2.706e-06 | 1.31e+04 | 636 |
| 49 | torus_unique | 500 | 2.144e-09 | 0.0001383 | 1.65e-06 | 6.45e+04 | 770 |
| 100 | torus_unique | 500 | 9.783e-10 | 0.0003719 | 9.094e-07 | 3.8e+05 | 930 |
| 4 | exponential | 500 | 3.11e-08 | 8.947e-06 | 1.344e-05 | 288 | 432 |
| 9 | exponential | 500 | 9.521e-09 | 4.388e-05 | 7.123e-06 | 4.61e+03 | 748 |
| 25 | exponential | 500 | 4.593e-09 | 7.87e-05 | 2.788e-06 | 1.71e+04 | 607 |
| 49 | exponential | 1 | 1.273 | 0.0001082 | 1.865e-06 | 8.5e-05 | 1.47e-06 |
| 100 | exponential | 1 | 1.227 | 0.0001333 | 1.09e-06 | 0.000109 | 8.89e-07 |

Ratios above one favor DDA-SGD. All four variance pairs are in [comparison.csv](comparison.csv).

![Final error](comparison_final_error.png)
