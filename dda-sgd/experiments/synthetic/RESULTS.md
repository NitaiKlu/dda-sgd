# Fixed-momentum DDA-SGD: synthetic least squares

**Result.** DDA-SGD has lower mean final local squared error than DSGD and
DAT-SGD in all **40 tuning configurations**. It selects **B=500 in 36** and
**B=1000 in the four 100-worker ring settings**. With these choices frozen,
it wins all **30 paired comparisons** against each baseline on seeds 8–12
(six settings: M=9,25,100, ring/torus, σ²=ζ²=1; 15 problem draws shared
across the two graphs). On the 100-worker ring,
the ratio of DAT's mean error to DDA's is **7.84**.

**Protocol.** Dimension 50; M∈{4,9,25,49,100}; ring and square torus;
σ²,ζ²∈{1,10}; shared standard-normal initialization. Each worker minimizes
an unnormalized quadratic, with independent additive Gaussian gradient noise.
Data, initialization and chronological noise are paired across algorithms.
Error is the mean worker squared distance to the true global optimum.

Both DDA momenta are **0.9**, θ=0.1 and gossip stepsize=0.5; this is the
constant-momentum variant of manuscript Algorithm 1. Seeds 0–2 select one
(B,η) per configuration: B∈{1,5,10,50,100,500,1000,5000} and
η∈{0.0001,0.0005,0.001,0.005,0.01,0.05,0.1}. Each baseline selects η
from the same grid. η is DDA's effective primal step; its dual step is 10η.

**Limits.** The budget is 100,000 gradient samples and gossip rounds per
worker, including DDA's terminal block with B unused samples. DDA has
100000/B−1 optimization updates. DSGD/DDA communicate one vector per round;
DAT communicates two. DDA gets more tuning choices. These results establish
neither equal-runtime superiority nor the isolated benefit of acceleration:
an unaccelerated pipeline control matches or beats DDA in some torus settings.
DSGD is last-iterate; DAT returns its averaged query; DDA returns its mixed
primal. Time-averaged DSGD, image classification and the theorem's parameter
schedule are unevaluated. Published-figure reproduction remains partial.
Exact historical code/manuscript snapshots were not archived; the sharing
bundle includes explicitly labeled review-time snapshots.

## Block-length sensitivity

The same constant-momentum method was evaluated on a denser grid,
B ∈ {1, 2, 4, 5, 10, 16, 20, 25, 50, 100, 200, 250, 400, 500, 625, 1000, 1250, 2000, 2500, 5000},
on the ring, the square torus, and the one-peer exponential graph.
The learning rate is retuned at each B. Ring and torus values at the ten
previously completed lengths are the archived runs; a recomputation of the
overlapping cells agrees to a relative gap of 2.6×10⁻¹⁵. The exponential
graph had not been run. It is time-varying and directed, so it is outside
the theorem's fixed symmetric gossip assumption, and the simulator applies
the recurrence round by round.

On the ring and torus the error is a sharp valley in B. Lengths 2, 4 and 5
diverge. Errors of order 1 at B=1 fall to between 10⁻¹⁰ and 10⁻⁷ once B is
a few hundred, then rise again toward order 1 at B=5000, where only 19
optimization updates remain. The minimizing length is 200–500 on the smaller graphs and on the torus,
and 1000–1250 on the 100-worker ring. Near that minimum the error changes
by a small factor. At B≤50 or B≥2500 it is orders of magnitude larger.
Setting σ²=10 moves the four-worker minimizer from 500 to 200 on every
graph, and ζ²=10 moves the 100-worker ring minimizer from 1000 to 1250.
The other selected lengths do not change with the variance pair. The full grid, including all four variance pairs, is in
[the block-length report](results/dda_b_dense/BLOCK_SENSITIVITY.md).

On the one-peer exponential graph the same valley appears for M≤25, and the
minimizer is B=400, 500 or 625. At M=49 and M=100 every block with B≥4
diverges or exceeds any useful accuracy, for all four variance pairs, and
the best remaining choice is B=1 with error about 1.3 (ζ²=1) or about 11
(ζ²=10). A separate consensus calculation shows why: gossip momentum 0.9
contracts on this graph at M≤25, but at M=49 the same accelerated gossip
map amplifies disagreement. Momentum 0 and 0.5 do not. The practical
momentum used throughout these experiments is therefore stable on the two
symmetric graphs and unstable on the larger exponential instances.

![Block length, σ²=ζ²=1](results/dda_b_dense/block_sensitivity_main.png)

### Ring, σ²=ζ²=1

| Workers | B=1 | B=2 | B=4 | B=5 | B=10 | B=16 | B=20 | B=25 | B=50 | B=100 | B=200 | B=250 | B=400 | B=500 | B=625 | B=1000 | B=1250 | B=2000 | B=2500 | B=5000 | Selected B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 1.074 | inf | inf | inf | 2.321 | 1.835e+08 | 0.2973 | 0.09764 | 8.52e-08 | 3.202e-08 | 7.403e-08 | 5.882e-08 | 3.885e-08 | 3.11e-08 | 6.868e-08 | 3.132e-05 | 0.0004886 | 0.02817 | 0.1014 | 2.081 | 500 |
| 9 | 1.126 | inf | inf | inf | inf | 2.803e+47 | 0.6588 | 0.5296 | 0.04048 | 5.617e-06 | 5.649e-09 | 4.699e-09 | 1.152e-08 | 9.521e-09 | 1.657e-08 | 1.345e-05 | 0.0002647 | 0.01559 | 0.09617 | 2.088 | 250 |
| 25 | 1.127 | inf | inf | inf | inf | 7.807e+107 | 2.631e+57 | 2.164e+06 | 3.54e+04 | 0.0009438 | 2.841e-09 | 1.846e-09 | 1.036e-09 | 4.257e-09 | 6.923e-09 | 8.188e-06 | 0.0001535 | 0.01692 | 0.07104 | 1.289 | 400 |
| 49 | 1.106 | inf | inf | inf | inf | 1.593e+100 | 4.502e+64 | 1.688e+41 | 556.7 | 0.04477 | 4.031e-06 | 2.368e-08 | 6.283e-10 | 2.144e-09 | 4.212e-09 | 7.226e-06 | 0.0001821 | 0.01609 | 0.05451 | 1.198 | 400 |
| 100 | 1.075 | inf | inf | inf | inf | 5.666e+98 | 1.621e+66 | 1.763e+41 | 1236 | 0.07683 | 0.04626 | 0.04404 | 0.01487 | 0.003936 | 0.0006046 | 9.152e-05 | 0.0001431 | 0.01014 | 0.07511 | 0.8687 | 1000 |

### Torus, σ²=ζ²=1

| Workers | B=1 | B=2 | B=4 | B=5 | B=10 | B=16 | B=20 | B=25 | B=50 | B=100 | B=200 | B=250 | B=400 | B=500 | B=625 | B=1000 | B=1250 | B=2000 | B=2500 | B=5000 | Selected B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 1.084 | inf | inf | inf | 2.362 | 6.474e+08 | 0.3026 | 0.1249 | 9.285e-08 | 3.202e-08 | 7.403e-08 | 5.882e-08 | 3.885e-08 | 3.11e-08 | 6.868e-08 | 3.132e-05 | 0.0004886 | 0.02817 | 0.1014 | 2.081 | 500 |
| 9 | 1.112 | inf | inf | inf | 222.7 | 3.184e+13 | 0.2798 | 0.01777 | 5.631e-07 | 9.889e-09 | 5.649e-09 | 4.699e-09 | 1.152e-08 | 9.521e-09 | 1.657e-08 | 1.345e-05 | 0.0002647 | 0.01559 | 0.09617 | 2.088 | 250 |
| 25 | 1.099 | inf | inf | inf | 2.026e+168 | 2.184e+09 | 0.4128 | 4.591e+10 | 0.00744 | 1.121e-08 | 2.342e-09 | 1.835e-09 | 1.036e-09 | 4.257e-09 | 6.923e-09 | 8.188e-06 | 0.0001535 | 0.01692 | 0.07104 | 1.289 | 400 |
| 49 | 1.089 | inf | inf | inf | inf | 7.102e+44 | 650.9 | 2.013e+06 | 0.03278 | 6.777e-07 | 9.37e-10 | 7.764e-10 | 6.283e-10 | 2.144e-09 | 4.212e-09 | 7.226e-06 | 0.0001821 | 0.01609 | 0.05451 | 1.198 | 400 |
| 100 | 1.065 | inf | inf | inf | 5.734e+180 | 1.518e+98 | 3.543e+58 | 5.323e+08 | 26.21 | 0.0001149 | 4.93e-10 | 3.872e-10 | 3.028e-10 | 9.783e-10 | 1.611e-09 | 5.238e-06 | 0.0001416 | 0.01014 | 0.07511 | 0.8687 | 400 |

### One-peer exponential, σ²=ζ²=1

| Workers | B=1 | B=2 | B=4 | B=5 | B=10 | B=16 | B=20 | B=25 | B=50 | B=100 | B=200 | B=250 | B=400 | B=500 | B=625 | B=1000 | B=1250 | B=2000 | B=2500 | B=5000 | Selected B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 1.122 | 1.032 | inf | inf | 0.9756 | 8.821e+08 | 30.57 | 0.2747 | 5.108e-06 | 3.202e-08 | 7.403e-08 | 5.882e-08 | 3.885e-08 | 3.11e-08 | 6.868e-08 | 3.132e-05 | 0.0004886 | 0.02817 | 0.1014 | 2.081 | 500 |
| 9 | 1.252 | 2.004 | inf | inf | 1.068e+09 | 3.063e+119 | 4.583e+15 | 3.085 | 1.73e+10 | 0.09139 | 1.737e-05 | 8.095e-08 | 1.155e-08 | 9.521e-09 | 1.657e-08 | 1.345e-05 | 0.0002647 | 0.01559 | 0.09617 | 2.088 | 500 |
| 25 | 1.32 | 1.807 | inf | inf | 4.54e+88 | 4.089e+106 | 1.099e+83 | 6.692e+19 | 1.896 | 0.577 | 0.00125 | 4.822e-05 | 6.642e-09 | 4.593e-09 | 6.922e-09 | 8.188e-06 | 0.0001535 | 0.01692 | 0.07104 | 1.289 | 500 |
| 49 | 1.273 | 2.023 | inf | inf | 1.285e+142 | 1.053e+157 | 2.536e+190 | 3.678e+75 | 2.597e+141 | 2.43e+08 | inf | inf | inf | inf | inf | inf | inf | inf | inf | inf | 1 |
| 100 | 1.227 | 1.914 | inf | inf | inf | 1.121e+147 | 4.004e+140 | 9.989e+159 | inf | inf | inf | inf | inf | inf | inf | inf | inf | inf | inf | inf | 1 |

## Theorem momenta

The same grid was rerun with the momenta from Theorem 1. Gossip momentum is
β_g = (1−√(ρ/2))/(1+√(ρ/2)), where ρ = 1−λ₂(P). On the ring this is 0.27,
0.56, 0.81, 0.90 and 0.95 at M = 4, 9, 25, 49 and 100. On the torus it is
0.27, 0.29, 0.46, 0.57 and 0.67. Optimization momentum is m_0 = 0 and
m_t = (t−1)/(t+2), with θ_t = 2/(t+2). The searched η is still the effective
primal step, so the dual step is η/θ_t. The theorem's factor 1/(128L) is not
used. For the one-peer graph, ρ is the gap of the symmetric part of the
offset-1 matrix, which gives β_g = 0.91 at M = 49 and 0.96 at M = 100.

On the ring and torus the valley remains. The minimizing length is again a
few hundred. With this schedule the floor is higher than constant momentum
0.9 on the well-mixed graphs, by about 10–30× at σ² = ζ² = 1. The exception
is the 100-worker ring: theorem momenta reach 6.0×10⁻⁷ at B = 625, against
9.2×10⁻⁵ at B = 1000 with constant momentum. Once a block mixes, ring, torus
and exponential again agree. At M = 25 and B = 400 all three graphs finish
at 2.85×10⁻⁸.

The one-peer graph at M = 49 and M = 100 still diverges for every B ≥ 2.
The formula, applied to the one-step gap, asks for more momentum than 0.9,
and one block of 500 steps still amplifies disagreement (norm about 3×10⁷ at
M = 49 and about 10¹⁷ at M = 100). The only finite choice is B = 1, with
error 71 and 40 at σ² = ζ² = 1, worse than the constant-momentum B = 1 errors
near 1.3. Each entry below is the best block length on that schedule, at
σ² = ζ² = 1. Full grids are in
[the theorem-momentum report](results/dda_b_paper/PAPER_MOMENTUM.md).

| M | Ring, constant / theorem | Torus, constant / theorem | Exponential, constant / theorem |
| --- | --- | --- | --- |
| 4 | 3.1×10⁻⁸ / 5.0×10⁻⁷ | 3.1×10⁻⁸ / 5.0×10⁻⁷ | 3.1×10⁻⁸ / 5.0×10⁻⁷ |
| 9 | 4.7×10⁻⁹ / 9.1×10⁻⁸ | 4.7×10⁻⁹ / 9.1×10⁻⁸ | 9.5×10⁻⁹ / 9.1×10⁻⁸ |
| 25 | 1.0×10⁻⁹ / 2.8×10⁻⁸ | 1.0×10⁻⁹ / 2.8×10⁻⁸ | 4.6×10⁻⁹ / 2.8×10⁻⁸ |
| 49 | 6.3×10⁻¹⁰ / 1.4×10⁻⁸ | 6.3×10⁻¹⁰ / 1.4×10⁻⁸ | 1.3 / 71 |
| 100 | 9.2×10⁻⁵ / 6.0×10⁻⁷ | 3.0×10⁻¹⁰ / 8.1×10⁻⁹ | 1.2 / 40 |

![Theorem versus constant momentum](results/dda_b_paper/paper_vs_constant.png)

**Evidence.** [Independent adversarial review](ADVERSARIAL_REVIEW.md),
[final-error and convergence figures](results/dda_simple_comparison/REPORT.md),
[B sensitivity and complete tables](results/dda_simple_comparison/BLOCK_LENGTH_REPORT.md),
[new-seed validation](results/dda_simple_heldout/REPORT.md),
[pipeline controls](results/dda_diagnostics/REPORT.md),
[reproduction commands](README.md#latest-simple-block-length-grid).
Raw NPZ trials, configurations, CSV results and audits are retained under
`results/`; earlier runs have been preserved.
