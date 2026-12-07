# DDA-SGD controls and block-length sensitivity

The unaccelerated control uses the same delayed minibatch/gossip pipeline and one-vector-per-micro-round budget, but optimization momentum and gossip momentum are both zero. Thus theta=1 and the dual step equals the effective primal rate. Both B and eta are retuned over the same initial grid. It retains minibatching and gossip interleaving; it is not ordinary last-iterate DSGD.

| Workers | Graph | DDA B / eta | Control B / eta | DDA error | Control error | Control / DDA |
| --- | --- | --- | --- | --- | --- | --- |
| 9 | ring | 500 / 0.0005 | 500 / 0.005 | 9.5213e-09 | 1.5243e-08 | 1.6 |
| 9 | torus_unique | 500 / 0.0005 | 100 / 0.0005 | 9.5213e-09 | 5.466e-09 | 0.574 |
| 25 | ring | 500 / 0.0005 | 500 / 0.001 | 4.2569e-09 | 0.00050501 | 1.19e+05 |
| 25 | torus_unique | 500 / 0.0005 | 100 / 0.0005 | 4.2569e-09 | 2.5135e-09 | 0.59 |
| 100 | ring | 500 / 0.0001 | 500 / 0.001 | 0.0039365 | 0.090719 | 23 |
| 100 | torus_unique | 500 / 0.0005 | 500 / 0.005 | 9.7833e-10 | 1.4296e-09 | 1.46 |

Ratios above one favor DDA. This is the σ²=ζ²=1 setting with the original three tuning seeds, not held-out evaluation. A small ratio improvement or a control win shows that batching/mixing between updates can explain substantial gains over ordinary DSGD/DAT; the main comparison alone does not isolate acceleration. The control changes both momentum mechanisms together and cannot separate their individual contributions.

## Additional B=1000 check on the 100-worker ring

This was added after the initial grid selected its largest B. Both momenta remain 0.9; only the longer block and the same seven rates are evaluated. It is a separate, adaptively chosen sensitivity diagnostic and does not replace the initial grid or change its frozen-parameter validation.

| σ² | ζ² | Initial selected B | Initial grid error | B=1000 eta | B=1000 error | Initial / boundary | DAT / boundary |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 500 | 0.0039365 | 0.001 | 9.1516e-05 | 43 | 7.28 |
| 1 | 10 | 500 | 0.03339 | 0.0005 | 0.00029769 | 112 | 3.37 |
| 10 | 1 | 500 | 0.0039365 | 0.001 | 9.1557e-05 | 43 | 7.29 |
| 10 | 10 | 500 | 0.03339 | 0.0005 | 0.00029773 | 112 | 3.37 |

For the 100-worker ring, the exact disagreement operator norm of a restarted gossip block at beta=0.9 and alpha=0.5 is 0.0323569 at B=500 and 0.000976291 at B=1000. These are spectral calculations of the actual recurrence, not fits to final errors. At M≤49, B=500 already makes the ring operator norm ≤1.7e-10; the torus norm is ≤2.2e-16 even at M=100. Fixing momentum therefore does not remove the network dependence of the required block length.

All diagnostics have the same shared initialization and total 100,000 gradient/gossip-round budget as the primary experiment. Raw candidate grids, states, trajectories and divergence rounds remain in their source run directories. [Diagnostic audits](audit.json), [control values](unaccelerated_control.csv), [longer-block values](longer_block.csv).
