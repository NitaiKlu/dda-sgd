"""Algorithm 2: gradient at the averaged query; local updates then two gossip states."""

from __future__ import annotations

from typing import Callable

import numpy as np


def dat_sgd_step(
    parameters: np.ndarray,
    queries: np.ndarray,
    gradients: np.ndarray,
    learning_rate: float | np.ndarray,
    mix: Callable[[np.ndarray, int], np.ndarray],
    step: int,
    weight: float = 1.0,
    previous_weight_sum: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (w_{t+1}, x_{t+1}), with gradients evaluated at x_t.

    ``step`` is zero-based; with constant unit weights, alpha_t/alpha_{1:t}
    is 1/(step+1). The first round discards x_1 in the local average.
    General weights require their cumulative sum through the previous round.
    Stacking states packs the two gossip operations into one operator call;
    it still communicates both vectors and uses the same P_t for each.
    """
    if step < 0 or not np.isfinite(weight) or weight < 0:
        raise ValueError("step and weight must be nonnegative")
    if previous_weight_sum is None:
        if weight != 1:
            raise ValueError("non-unit weights require previous_weight_sum")
        previous_weight_sum = float(step)
    total = previous_weight_sum + weight
    if not np.isfinite(total) or not np.isfinite(previous_weight_sum) or previous_weight_sum < 0 or total <= 0:
        raise ValueError("cumulative weight must be finite and positive")
    local_parameters = parameters - learning_rate * weight * gradients
    fraction = weight / total
    local_queries = (1 - fraction) * queries + fraction * local_parameters
    mixed = mix(np.stack((local_parameters, local_queries)), step)
    return mixed[0], mixed[1]
