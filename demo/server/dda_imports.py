"""Import the original, read-only DDA-SGD code from ../../dda-sgd.

Bytecode writing is disabled first, so importing never creates __pycache__
folders inside dda-sgd/.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True

THESIS_ROOT = Path(__file__).resolve().parents[2]
DDA_REPO = THESIS_ROOT / "dda-sgd"
if not (DDA_REPO / "experiments" / "common" / "dda_sgd.py").is_file():
    raise SystemExit(f"Cannot find the original code at {DDA_REPO}")
if str(DDA_REPO) not in sys.path:
    sys.path.insert(0, str(DDA_REPO))

from experiments.common.dsgd import dsgd_step  # noqa: E402
from experiments.common.dat_sgd import dat_sgd_step  # noqa: E402
from experiments.common.dda_sgd import (  # noqa: E402
    accelerated_gossip_step, dda_sgd_update, paper_gossip_momentum, paper_optimization_schedule)
from experiments.common.topologies import Topology  # noqa: E402
from experiments.synthetic.problem import LeastSquares  # noqa: E402
from experiments.synthetic.run import record_steps, simulate  # noqa: E402
from experiments.synthetic.dda_run import gossip_polynomials, simulate_dda  # noqa: E402

__all__ = ["dsgd_step", "dat_sgd_step", "accelerated_gossip_step", "dda_sgd_update",
           "paper_gossip_momentum", "paper_optimization_schedule", "Topology", "LeastSquares",
           "record_steps", "simulate", "gossip_polynomials", "simulate_dda", "DDA_REPO"]
