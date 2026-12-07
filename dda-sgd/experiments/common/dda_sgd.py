"""Objective-independent recurrences from body.tex Algorithm 1 (DDA-SGD).

Arrays use (..., workers, parameters). Gossip momentum restarts every block;
the primal update uses the unmixed X_t, exactly as in the manuscript.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def paper_gossip_momentum(gap: float) -> float:
    """Theorem 1: β_g = (1-√(ρ/2))/(1+√(ρ/2)), for spectral gap ρ."""
    if not np.isfinite(gap) or not 0 < gap <= 2:
        raise ValueError("spectral gap must lie in (0, 2]")
    root = float(np.sqrt(gap / 2))
    return (1 - root) / (1 + root)


def paper_optimization_schedule(step: int) -> tuple[float, float, float]:
    """Return (θ_t, m_t, m_{t+1}) for a nonterminal macro-step.

    Theorem 1 uses θ_t = 2/(t+2), m_0 = 0 and m_t = (t-1)/(t+2) for t ≥ 1.
    These satisfy m_t = θ_t (1-θ_{t-1})/θ_{t-1} after the first step.
    """
    if step < 0:
        raise ValueError("macro-step must be nonnegative")
    theta = 2 / (step + 2)
    query_momentum = 0 if step == 0 else (step - 1) / (step + 2)
    next_query_momentum = step / (step + 3)
    return theta, query_momentum, next_query_momentum


def accelerated_gossip_step(current: np.ndarray, previous: np.ndarray,
                            mix: Callable, step: int, *, momentum: float = .9,
                            stepsize: float = .5) -> np.ndarray:
    if not 0 <= momentum < 1 or not 0 < stepsize <= 1:
        raise ValueError("invalid gossip momentum or stepsize")
    extrapolated = current + momentum * (current - previous)
    return (1 - stepsize) * extrapolated + stepsize * mix(extrapolated, step)


def dda_sgd_update(primal: np.ndarray, dual: np.ndarray, mixed: np.ndarray,
                   previous_mixed: np.ndarray, gradients: np.ndarray,
                   dual_stepsize: float | np.ndarray, *, averaging_weight: float,
                   query_momentum: float, next_query_momentum: float
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_{t+1}, Z_{t+1}, Q_{t+1}) after one gossip/minibatch block.

    Q_{t+1} is prepared independently of G_t. For the fixed-momentum practical
    variant, theta=1-m and eta_dual=eta_primal/theta. Then, after startup,
    m=theta*(1-theta_previous)/theta_previous, as required by the primal/dual
    identity. The compensation coefficient is m*(1+m_next), not m.
    """
    if not 0 <= averaging_weight <= 1:
        raise ValueError("averaging_weight must lie in [0, 1]")
    if not 0 <= query_momentum < 1 or not 0 <= next_query_momentum < 1:
        raise ValueError("query momenta must lie in [0, 1)")
    if np.any(~np.isfinite(dual_stepsize)) or np.any(np.asarray(dual_stepsize) < 0):
        raise ValueError("dual_stepsize must be finite and nonnegative")
    query = mixed + query_momentum * (1 + next_query_momentum) * (mixed - previous_mixed)
    next_dual = dual - dual_stepsize * gradients
    next_primal = (1 - averaging_weight) * primal + averaging_weight * next_dual
    return next_primal, next_dual, query
