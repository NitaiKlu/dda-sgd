# Fixed-momentum DDA-SGD evaluation

Implemented from `body.tex` Algorithm 1. This is a practical constant-momentum variant, not the theorem's scheduled parameters.

Optimization momentum m=0.9, theta=0.1; compensated-query coefficient m(1+m)=1.71 (m_0=0 at startup). Gossip beta=0.9, alpha=0.5, with restart at each block. The grid's eta denotes the effective primal step; the dual step is eta/theta. The unmixed X is used in the primal update, and the output is the mixed primal, exactly as in the manuscript.

Each selected run uses 100,000 gradient samples per worker and exactly that many one-vector gossip rounds. B final samples are charged but unused in a terminal gossip block, so there are K/B-1 actual primal updates. DSGD gossips one vector per round; DAT-SGD gossips two. Equal rounds/sample budgets do not imply equal runtime, payload, or number of primal updates.

Dimension 50; workers [4, 9, 25, 49, 100]; four variance settings; seeds [0, 1, 2]; common standard-normal initialization. Data, initial points, optima and chronological Gaussian noise streams are paired. DDA grid: B=[1, 4, 16, 100, 500], eta=[0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]. One (B, eta) is selected per configuration by mean final error across seeds. Baselines select one eta over the same seven-rate grid. DDA receives a larger tuning budget; three training seeds alone are not a generalization test.

DDA has lower selected final error than DSGD in 40/40 configurations and DAT-SGD in 36/40 configurations. Selected B counts: {500: 40}.

The [fresh-seed evaluation](../dda_heldout/REPORT.md) freezes these parameters before testing seeds 3–7. The [unaccelerated pipeline and longer-block diagnostics](../dda_diagnostics/REPORT.md) separate batching effects from acceleration and investigate the four 100-worker ring exceptions. The [B=1000 fresh-seed evaluation](../dda_boundary_heldout/REPORT.md) confirms that correction separately, without modifying the initial grid.

| Workers | Graph | DDA B | DDA eta | DDA error | DSGD / DDA | DAT / DDA |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | ring | 500 | 0.0005 | 3.1099e-08 | 156 | 430 |
| 4 | torus_unique | 500 | 0.0005 | 3.1099e-08 | 186 | 430 |
| 9 | ring | 500 | 0.0005 | 9.5213e-09 | 3.17e+04 | 673 |
| 9 | torus_unique | 500 | 0.0005 | 9.5213e-09 | 991 | 734 |
| 25 | ring | 500 | 0.0005 | 4.2569e-09 | 1.43e+06 | 1.59e+03 |
| 25 | torus_unique | 500 | 0.0005 | 4.2569e-09 | 1.31e+04 | 636 |
| 49 | ring | 500 | 0.0005 | 2.144e-09 | 8.83e+06 | 1.42e+04 |
| 49 | torus_unique | 500 | 0.0005 | 2.144e-09 | 6.45e+04 | 770 |
| 100 | ring | 500 | 0.0001 | 0.0039365 | 10.8 | 0.169 |
| 100 | torus_unique | 500 | 0.0005 | 9.7833e-10 | 3.8e+05 | 930 |

Ratios above one favor DDA. Raw errors, rates, block lengths and sample standard deviations for all configurations are in [paired_comparison.csv](paired_comparison.csv).

The comparison uses last-iterate DSGD, DAT's final averaged query, and DDA's final mixed primal. It does not compare with time-averaged DSGD. Changing B also changes minibatching and the number of optimization updates; this comparison alone cannot attribute any benefit specifically to the two acceleration mechanisms.

Ring and torus are fixed symmetric graphs. The directed one-peer exponential graph is excluded because it violates this algorithm's assumptions. Torus uses the existing distinct-neighbor convention at M=4.

Numerical audit: 600 DDA seed/block files; 1720 candidates completed without triggering the divergence threshold and 2480 were terminated. This completion count is not a mathematical stability guarantee. Final metrics were recomputed from saved output states, all 40 joint selections were checked, both baseline grids were audited, and every selected problem and initial point was checked for equality. See [audit.json](audit.json).

DDA convergence is plotted only at completed macro-block boundaries, when the mixed primal is available. Intermediate gossip states can have large periodic disagreement and are not the completed algorithm outputs. Dense macro trajectories preserve and verify every original recorded checkpoint and final state; their audit is in `../dda_m09_full/curves_macro/audit.json`. The initially plotted internal gossip states are retained separately in [convergence_internal_gossip.png](convergence_internal_gossip.png).

![Ring](final_error_ring.png)

![Torus](final_error_torus_unique.png)

![Convergence](convergence.png)
