"""Algorithm 1: simultaneous local SGD updates, followed by gossip."""

from __future__ import annotations

from typing import Callable

import numpy as np


def dsgd_step(
    parameters: np.ndarray,
    gradients: np.ndarray,
    learning_rate: float | np.ndarray,
    mix: Callable[[np.ndarray, int], np.ndarray],
    step: int,
) -> np.ndarray:
    """Update arrays shaped (..., workers, parameters), without mutating inputs.

    Gradients must be evaluated at the current local parameters. ``mix``
    implements one synchronous communication round, including self weights.
    A rate array can be broadcast over leading trial axes.
    """
    return mix(parameters - learning_rate * gradients, step)
