# Dense block-length sensitivity for fixed-momentum DDA-SGD

Constant optimization momentum 0.9, averaging weight θ=0.1, gossip momentum 0.9 and gossip stepsize 0.5 are unchanged. The block lengths are B=[1, 2, 4, 5, 10, 16, 20, 25, 50, 100, 200, 250, 400, 500, 625, 1000, 1250, 2000, 2500, 5000]. Each value divides the budget of 100,000 gradient samples and one-vector gossip rounds per worker. The learning rate is chosen separately at each B from the seven-rate grid, using the mean final local squared error on seeds 0–2. Ring and torus results at B ∈ {1, 4, 5, 10, 16, 50, 100, 500, 1000, 5000} are the archived grids. The remaining ring and torus lengths, and every exponential length, are new runs with the same initialization, data and noise streams.

The one-peer exponential graph is the time-varying directed graph from the comparison protocol. It is outside the fixed symmetric gossip assumption of the theorem, and it is simulated round by round rather than with the cached symmetric operator.

Recomputed cells that already existed in an earlier partial grid agree with that grid; the largest relative gap on 714 overlapping cells is 2.57e-15.

Selected block lengths, counting all four variance pairs (20 configurations per graph):

- ring: {200: 2, 250: 4, 400: 8, 500: 2, 1000: 2, 1250: 2}
- torus_unique: {200: 2, 250: 4, 400: 12, 500: 2}
- exponential: {1: 8, 200: 2, 400: 1, 500: 8, 625: 1}

The tables below are σ²=ζ²=1. All four variance pairs are in [best_per_block.csv](best_per_block.csv). Triangles and crosses in the figures follow the earlier block-length reports.

## ring, σ²=ζ²=1

| Workers | B=1 | B=2 | B=4 | B=5 | B=10 | B=16 | B=20 | B=25 | B=50 | B=100 | B=200 | B=250 | B=400 | B=500 | B=625 | B=1000 | B=1250 | B=2000 | B=2500 | B=5000 | Selected B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 1.074 | inf | inf | inf | 2.321 | 1.835e+08 | 0.2973 | 0.09764 | 8.52e-08 | 3.202e-08 | 7.403e-08 | 5.882e-08 | 3.885e-08 | 3.11e-08 | 6.868e-08 | 3.132e-05 | 0.0004886 | 0.02817 | 0.1014 | 2.081 | 500 |
| 9 | 1.126 | inf | inf | inf | inf | 2.803e+47 | 0.6588 | 0.5296 | 0.04048 | 5.617e-06 | 5.649e-09 | 4.699e-09 | 1.152e-08 | 9.521e-09 | 1.657e-08 | 1.345e-05 | 0.0002647 | 0.01559 | 0.09617 | 2.088 | 250 |
| 25 | 1.127 | inf | inf | inf | inf | 7.807e+107 | 2.631e+57 | 2.164e+06 | 3.54e+04 | 0.0009438 | 2.841e-09 | 1.846e-09 | 1.036e-09 | 4.257e-09 | 6.923e-09 | 8.188e-06 | 0.0001535 | 0.01692 | 0.07104 | 1.289 | 400 |
| 49 | 1.106 | inf | inf | inf | inf | 1.593e+100 | 4.502e+64 | 1.688e+41 | 556.7 | 0.04477 | 4.031e-06 | 2.368e-08 | 6.283e-10 | 2.144e-09 | 4.212e-09 | 7.226e-06 | 0.0001821 | 0.01609 | 0.05451 | 1.198 | 400 |
| 100 | 1.075 | inf | inf | inf | inf | 5.666e+98 | 1.621e+66 | 1.763e+41 | 1236 | 0.07683 | 0.04626 | 0.04404 | 0.01487 | 0.003936 | 0.0006046 | 9.152e-05 | 0.0001431 | 0.01014 | 0.07511 | 0.8687 | 1000 |

## torus_unique, σ²=ζ²=1

| Workers | B=1 | B=2 | B=4 | B=5 | B=10 | B=16 | B=20 | B=25 | B=50 | B=100 | B=200 | B=250 | B=400 | B=500 | B=625 | B=1000 | B=1250 | B=2000 | B=2500 | B=5000 | Selected B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 1.084 | inf | inf | inf | 2.362 | 6.474e+08 | 0.3026 | 0.1249 | 9.285e-08 | 3.202e-08 | 7.403e-08 | 5.882e-08 | 3.885e-08 | 3.11e-08 | 6.868e-08 | 3.132e-05 | 0.0004886 | 0.02817 | 0.1014 | 2.081 | 500 |
| 9 | 1.112 | inf | inf | inf | 222.7 | 3.184e+13 | 0.2798 | 0.01777 | 5.631e-07 | 9.889e-09 | 5.649e-09 | 4.699e-09 | 1.152e-08 | 9.521e-09 | 1.657e-08 | 1.345e-05 | 0.0002647 | 0.01559 | 0.09617 | 2.088 | 250 |
| 25 | 1.099 | inf | inf | inf | 2.026e+168 | 2.184e+09 | 0.4128 | 4.591e+10 | 0.00744 | 1.121e-08 | 2.342e-09 | 1.835e-09 | 1.036e-09 | 4.257e-09 | 6.923e-09 | 8.188e-06 | 0.0001535 | 0.01692 | 0.07104 | 1.289 | 400 |
| 49 | 1.089 | inf | inf | inf | inf | 7.102e+44 | 650.9 | 2.013e+06 | 0.03278 | 6.777e-07 | 9.37e-10 | 7.764e-10 | 6.283e-10 | 2.144e-09 | 4.212e-09 | 7.226e-06 | 0.0001821 | 0.01609 | 0.05451 | 1.198 | 400 |
| 100 | 1.065 | inf | inf | inf | 5.734e+180 | 1.518e+98 | 3.543e+58 | 5.323e+08 | 26.21 | 0.0001149 | 4.93e-10 | 3.872e-10 | 3.028e-10 | 9.783e-10 | 1.611e-09 | 5.238e-06 | 0.0001416 | 0.01014 | 0.07511 | 0.8687 | 400 |

## exponential, σ²=ζ²=1

| Workers | B=1 | B=2 | B=4 | B=5 | B=10 | B=16 | B=20 | B=25 | B=50 | B=100 | B=200 | B=250 | B=400 | B=500 | B=625 | B=1000 | B=1250 | B=2000 | B=2500 | B=5000 | Selected B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 1.122 | 1.032 | inf | inf | 0.9756 | 8.821e+08 | 30.57 | 0.2747 | 5.108e-06 | 3.202e-08 | 7.403e-08 | 5.882e-08 | 3.885e-08 | 3.11e-08 | 6.868e-08 | 3.132e-05 | 0.0004886 | 0.02817 | 0.1014 | 2.081 | 500 |
| 9 | 1.252 | 2.004 | inf | inf | 1.068e+09 | 3.063e+119 | 4.583e+15 | 3.085 | 1.73e+10 | 0.09139 | 1.737e-05 | 8.095e-08 | 1.155e-08 | 9.521e-09 | 1.657e-08 | 1.345e-05 | 0.0002647 | 0.01559 | 0.09617 | 2.088 | 500 |
| 25 | 1.32 | 1.807 | inf | inf | 4.54e+88 | 4.089e+106 | 1.099e+83 | 6.692e+19 | 1.896 | 0.577 | 0.00125 | 4.822e-05 | 6.642e-09 | 4.593e-09 | 6.922e-09 | 8.188e-06 | 0.0001535 | 0.01692 | 0.07104 | 1.289 | 500 |
| 49 | 1.273 | 2.023 | inf | inf | 1.285e+142 | 1.053e+157 | 2.536e+190 | 3.678e+75 | 2.597e+141 | 2.43e+08 | inf | inf | inf | inf | inf | inf | inf | inf | inf | inf | 1 |
| 100 | 1.227 | 1.914 | inf | inf | inf | 1.121e+147 | 4.004e+140 | 9.989e+159 | inf | inf | inf | inf | inf | inf | inf | inf | inf | inf | inf | inf | 1 |

![Main setting](block_sensitivity_main.png)

![Ring](block_sensitivity_ring.png)

![Torus](block_sensitivity_torus_unique.png)

![Exponential](block_sensitivity_exponential.png)
