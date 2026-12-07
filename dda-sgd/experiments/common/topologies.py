"""Sparse gossip operators; the worker axis is always the penultimate axis."""

from dataclasses import dataclass
from functools import cached_property
from math import isqrt

import numpy as np


@dataclass(frozen=True)
class Topology:
    name: str
    workers: int

    def __post_init__(self) -> None:
        if self.workers < 1:
            raise ValueError("workers must be positive")
        if self.name not in ("ring", "torus", "torus_unique", "exponential", "static_exponential"):
            raise ValueError(f"Unknown topology: {self.name}")
        if self.name in ("torus", "torus_unique") and isqrt(self.workers) ** 2 != self.workers:
            raise ValueError("torus requires a square number of workers")

    @property
    def period(self) -> int:
        return max(1, (self.workers - 1).bit_length()) if self.name == "exponential" else 1

    def spectral_gap(self) -> float:
        """Return 1-λ₂ of the symmetric gossip matrix used to set Theorem 1's β_g.

        Ring and torus are already symmetric. The one-peer matrix is a directed
        shift; its symmetric part at offset 1 is the fixed matrix to which the
        same formula is applied. That gap is a property of one round, not of
        the time-varying cycle.
        """
        matrix = self.mix(np.eye(self.workers), 0)
        if self.name == "exponential":
            matrix = (matrix + matrix.T) / 2
        eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2)
        gap = float(1 - eigenvalues[-2])
        if not np.isfinite(gap) or gap <= 0:
            raise ValueError(f"{self.name} with {self.workers} workers has no positive spectral gap")
        return gap

    @cached_property
    def static_matrix(self) -> np.ndarray:
        """Static directed exponential graph, for explicit diagnostic runs."""
        offsets = [0, *[1 << exponent for exponent in range((self.workers - 1).bit_length())]]
        matrix = np.zeros((self.workers, self.workers))
        for worker in range(self.workers):
            for offset in offsets:
                matrix[worker, (worker - offset) % self.workers] += 1 / len(offsets)
        return matrix

    def mix(self, values: np.ndarray, step: int) -> np.ndarray:
        """Apply P_t to each trial's local vectors in one communication round.

        Ring/torus average equally over self and the 2/4 directional neighbors.
        Repeated neighbors on small graphs retain their directional weights.
        Exponential uses 1/2 self + 1/2 peer at cyclic offsets 1, 2, 4, ... .
        The latter is directed and doubly stochastic, generally asymmetric.
        """
        if values.ndim < 2 or values.shape[-2] != self.workers:
            raise ValueError("Expected (..., workers, parameters) array")
        if step < 0:
            raise ValueError("step must be nonnegative")
        if self.workers == 1:
            return values.copy()
        if self.name == "ring":
            return (values + np.roll(values, 1, axis=-2) + np.roll(values, -1, axis=-2)) / 3
        if self.name == "exponential":
            offset = 1 << (step % self.period)
            return (values + np.roll(values, offset, axis=-2)) / 2
        if self.name == "static_exponential":
            dimension = values.shape[-1]
            flattened = values.reshape(-1, self.workers, dimension)
            packed = np.moveaxis(flattened, 0, -1).reshape(self.workers, -1)
            result = (self.static_matrix @ packed).reshape(self.workers, dimension, -1)
            return np.moveaxis(result, -1, 0).reshape(values.shape)
        side = isqrt(self.workers)
        grid = values.reshape(*values.shape[:-2], side, side, values.shape[-1])
        if self.name == "torus_unique" and side == 2:
            # Simple graph: each distinct neighbor appears once, plus self.
            mixed = (grid + np.roll(grid, 1, axis=-3) + np.roll(grid, 1, axis=-2)) / 3
            return mixed.reshape(values.shape)
        mixed = (grid + np.roll(grid, 1, axis=-3) + np.roll(grid, -1, axis=-3)
                 + np.roll(grid, 1, axis=-2) + np.roll(grid, -1, axis=-2)) / 5
        return mixed.reshape(values.shape)
