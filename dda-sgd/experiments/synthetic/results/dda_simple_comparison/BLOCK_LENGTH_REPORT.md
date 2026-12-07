# DDA-SGD block-length sweep

B=[1, 5, 10, 50, 100, 500, 1000, 5000], seven original learning rates, all 40 graph/worker/variance configurations, seeds 0–2. Both momenta remain 0.9; all other numerical settings match the earlier sweep. These are tuning-seed results.

Each trial has 100,000 allocated gradient samples and one-vector gossip rounds per worker. The B terminal samples are unused; optimization-update counts are B=1: 99,999, B=5: 19,999, B=10: 9,999, B=50: 1,999, B=100: 999, B=500: 199, B=1000: 99, B=5000: 19.

Selected B counts: {500: 36, 1000: 4}. The new grid beats DAT in 40/40 configurations and DSGD in 40/40. Compared with the previous B=[1, 4, 16, 100, 500] grid, the new grid has lower error in 4/40 and higher error in 0/40; the remaining configurations tie. The grids are evaluated separately; B=500 is retained in the new grid.

The table gives the best mean error at each B after selecting its learning rate; inf means every rate has at least one divergent seed. In the plots, triangles at 1000 mark finite errors exceeding the plotted range; crosses mark all-rate failure. Exact values, ratios and all four variance settings are saved in [best_per_block.csv](best_per_block.csv) and [against_previous_grid.csv](against_previous_grid.csv).

| Workers | Graph | B=1 | B=5 | B=10 | B=50 | B=100 | B=500 | B=1000 | B=5000 | Selected B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | ring | 1.074 | inf | 2.321 | 8.52e-08 | 3.202e-08 | 3.11e-08 | 3.132e-05 | 2.081 | 500 |
| 4 | torus_unique | 1.084 | inf | 2.362 | 9.285e-08 | 3.202e-08 | 3.11e-08 | 3.132e-05 | 2.081 | 500 |
| 9 | ring | 1.126 | inf | inf | 0.04048 | 5.617e-06 | 9.521e-09 | 1.345e-05 | 2.088 | 500 |
| 9 | torus_unique | 1.112 | inf | 222.7 | 5.631e-07 | 9.889e-09 | 9.521e-09 | 1.345e-05 | 2.088 | 500 |
| 25 | ring | 1.127 | inf | inf | 3.54e+04 | 0.0009438 | 4.257e-09 | 8.188e-06 | 1.289 | 500 |
| 25 | torus_unique | 1.099 | inf | 2.026e+168 | 0.00744 | 1.121e-08 | 4.257e-09 | 8.188e-06 | 1.289 | 500 |
| 49 | ring | 1.106 | inf | inf | 556.7 | 0.04477 | 2.144e-09 | 7.226e-06 | 1.198 | 500 |
| 49 | torus_unique | 1.089 | inf | inf | 0.03278 | 6.777e-07 | 2.144e-09 | 7.226e-06 | 1.198 | 500 |
| 100 | ring | 1.075 | inf | inf | 1236 | 0.07683 | 0.003936 | 9.152e-05 | 0.8687 | 1000 |
| 100 | torus_unique | 1.065 | inf | 5.734e+180 | 26.21 | 0.0001149 | 9.783e-10 | 5.238e-06 | 0.8687 | 500 |

Simulation uses the previously verified polynomial recurrence for long blocks, retaining the same charged communication protocol and chronological noise. 666 precisely paired existing seed/B files were reused and verified against recorded SHA-256 hashes; short new blocks use explicit gossip. Audits recompute errors from saved final states and check joint B/rate selection. See [block_audit.json](block_audit.json).

Larger B can improve gossip and reduces minibatch noise, but leaves fewer optimization updates. This sweep changes all three together and does not isolate their individual effects. B=5000 leaves 19 updates, and 5.0% of the gradient budget belongs to the terminal block.

[Paired baseline comparison](REPORT.md).

![Ring](block_sensitivity_ring.png)

![Torus](block_sensitivity_torus_unique.png)
