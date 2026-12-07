# DDA-SGD decade block-length sweep

B=[1, 10, 100, 1000, 10000], seven original learning rates, all 40 graph/worker/variance configurations, seeds 0–2. Both momenta remain 0.9; all other numerical settings match the earlier sweep. These are tuning-seed results.

Each trial has 100,000 allocated gradient samples and one-vector gossip rounds per worker. The B terminal samples are unused; optimization-update counts are B=1: 99,999, B=10: 9,999, B=100: 999, B=1000: 99, B=10000: 9.

Selected B counts: {100: 22, 1000: 18}. The new grid beats DAT in 33/40 configurations and DSGD in 40/40. Compared with the previous B=[1, 4, 16, 100, 500] grid, the new grid has lower error in 4/40 and higher error in 36/40. The grids are alternatives, not nested; B=500 is absent from the new grid.

The table gives the best mean error at each B after selecting its learning rate; inf means every rate has at least one divergent seed. In the plots, triangles at 1000 mark finite errors exceeding the plotted range; crosses mark all-rate failure. Exact values, ratios and all four variance settings are saved in [best_per_block.csv](best_per_block.csv) and [against_previous_grid.csv](against_previous_grid.csv).

| Workers | Graph | B=1 | B=10 | B=100 | B=1000 | B=10000 | Selected B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | ring | 1.074 | 2.321 | 3.202e-08 | 3.132e-05 | 4.272 | 100 |
| 4 | torus_unique | 1.084 | 2.362 | 3.202e-08 | 3.132e-05 | 4.272 | 100 |
| 9 | ring | 1.126 | inf | 5.617e-06 | 1.345e-05 | 2.297 | 100 |
| 9 | torus_unique | 1.112 | 222.7 | 9.889e-09 | 1.345e-05 | 2.297 | 100 |
| 25 | ring | 1.127 | inf | 0.0009438 | 8.188e-06 | 1.521 | 1000 |
| 25 | torus_unique | 1.099 | 2.026e+168 | 1.121e-08 | 8.188e-06 | 1.521 | 100 |
| 49 | ring | 1.106 | inf | 0.04477 | 7.226e-06 | 1.376 | 1000 |
| 49 | torus_unique | 1.089 | inf | 6.777e-07 | 7.226e-06 | 1.376 | 100 |
| 100 | ring | 1.075 | inf | 0.07683 | 9.152e-05 | 1.45 | 1000 |
| 100 | torus_unique | 1.065 | 5.734e+180 | 0.0001149 | 5.238e-06 | 1.45 | 1000 |

Simulation uses the previously verified polynomial recurrence for long blocks, retaining the same charged communication protocol and chronological noise. 252 precisely paired existing seed/B files were reused and verified against recorded SHA-256 hashes; short new blocks use explicit gossip. Audits recompute errors from saved final states and check joint B/rate selection. See [block_audit.json](block_audit.json).

Larger B improves gossip and reduces minibatch noise, but leaves fewer optimization updates. This sweep changes all three together and does not isolate their individual effects. B=10000 leaves only nine updates, and one tenth of the gradient budget belongs to the terminal block.

[Paired baseline comparison](REPORT.md).

![Ring](block_sensitivity_ring.png)

![Torus](block_sensitivity_torus_unique.png)
