# DDA-SGD synthetic experiments

The [synthetic results note](experiments/synthetic/RESULTS.md) summarizes the reviewed
fixed-momentum DDA-SGD comparison. The [adversarial review](experiments/synthetic/ADVERSARIAL_REVIEW.md)
documents independent checks and limitations. Figures, CSV tables and run metadata
are versioned under `experiments/synthetic/results/`; raw NPZ trials and generated ZIPs remain
local and are ignored, along with caches and downloaded paper source.

The shared algorithms and graph operators live in `experiments/common/`. A future FMNIST
experiment can use these without depending on the least-squares objective.

From the repository root:

```sh
python3 -m venv experiments/.venv
experiments/.venv/bin/python -m pip install -r experiments/requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/experiments/.mpl-cache" XDG_CACHE_HOME="$PWD/experiments/.cache"
experiments/.venv/bin/python -m unittest discover -s experiments/synthetic/tests -v
```

For a fresh full rerun, use the ignored `results/reproduced/` directory; the
archived metadata directories are intentionally protected against overwriting.
These commands compute the headline symmetric-graph comparison from scratch,
without needing the local raw archive:

```sh
experiments/.venv/bin/python -m experiments.synthetic.dda_run --block-lengths 1 5 10 50 100 500 1000 5000 --gossip-backend polynomial --jobs 4 --output experiments/synthetic/results/reproduced/dda
experiments/.venv/bin/python -m experiments.synthetic.run --initialization normal --topologies ring torus_unique --jobs 4 --output experiments/synthetic/results/reproduced/dsgd
experiments/.venv/bin/python -m experiments.synthetic.run --algorithm dat_sgd --initialization normal --topologies ring torus_unique --jobs 4 --output experiments/synthetic/results/reproduced/dat
experiments/.venv/bin/python -m experiments.synthetic.record_dda_curves experiments/synthetic/results/reproduced/dda --jobs 4
experiments/.venv/bin/python -m experiments.synthetic.validate_dda --dda experiments/synthetic/results/reproduced/dda --dsgd experiments/synthetic/results/reproduced/dsgd --dat experiments/synthetic/results/reproduced/dat --seeds 8 9 10 11 12 --jobs 4 --output experiments/synthetic/results/reproduced/heldout
experiments/.venv/bin/python -m experiments.synthetic.compare_dda --dda experiments/synthetic/results/reproduced/dda --dsgd experiments/synthetic/results/reproduced/dsgd --dat experiments/synthetic/results/reproduced/dat --validation ../heldout/REPORT.md --output experiments/synthetic/results/reproduced/comparison
```

The repository contains experiment code and results, without the manuscript.
DDA runs record a null manuscript hash when `body.tex` is absent, together with
hashes of the current experiment source files. The computation does not depend
on the manuscript. Historical metadata and hashes remain unchanged.
The adversarial review predates this standalone checkout; subsequent changes
cover paths and provenance handling, with no change to the numerical updates.

The [synthetic README](experiments/synthetic/README.md) retains historical experiment details
and commands. A compact sharing bundle can be generated with
`python3 -m experiments.synthetic.build_share_bundle` when the full local raw
archive and the manuscript `body.tex` are present. Its code and manuscript are labeled as snapshots at export
time; exact historical source snapshots were not archived.
