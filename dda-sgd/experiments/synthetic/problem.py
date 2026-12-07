"""Quadratic objectives and the exact global least-squares minimizer."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LeastSquares:
    matrices: np.ndarray
    targets: np.ndarray
    reference: np.ndarray
    offsets: np.ndarray
    hessians: np.ndarray
    linear: np.ndarray
    optimum: np.ndarray

    @classmethod
    def sample(cls, workers: int, dimension: int, heterogeneity_variance: float,
               rng: np.random.Generator) -> "LeastSquares":
        if workers < 1 or dimension < 1:
            raise ValueError("workers and dimension must be positive")
        if not np.isfinite(heterogeneity_variance) or heterogeneity_variance < 0:
            raise ValueError("heterogeneity variance must be finite and nonnegative")
        matrices = rng.normal(size=(workers, dimension, dimension))
        reference = rng.normal(size=dimension) / np.sqrt(dimension)
        offsets = rng.normal(size=(workers, dimension)) * np.sqrt(heterogeneity_variance / dimension)
        targets = np.einsum("mij,mj->mi", matrices, reference - offsets)
        hessians = matrices.swapaxes(-1, -2) @ matrices
        linear = np.einsum("mji,mj->mi", matrices, targets)
        # Solve the stacked problem, rather than treating x_sharp as x_star.
        optimum = np.linalg.lstsq(matrices.reshape(-1, dimension), targets.ravel(), rcond=None)[0]
        return cls(matrices, targets, reference, offsets, hessians, linear, optimum)

    def gradient(self, parameters: np.ndarray) -> np.ndarray:
        """Exact local gradients, with arbitrary leading trial dimensions."""
        # Treat all trials as multiple right-hand sides for each worker's H_i.
        # This uses matrix multiplication instead of repeating matrix-vector
        # products, which substantially reduces the full sweep's CPU cost.
        workers, dimension = self.linear.shape
        queries = np.moveaxis(parameters.reshape(-1, workers, dimension), 0, -1)
        products = np.moveaxis(self.hessians @ queries, -1, 0)
        return products.reshape(parameters.shape) - self.linear

    def metrics(self, parameters: np.ndarray) -> dict[str, np.ndarray]:
        """Paper's local squared error, plus consensus and excess-loss diagnostics."""
        difference = parameters - self.optimum
        average = parameters.mean(axis=-2)
        average_difference = average - self.optimum
        return {
            "error": np.mean(np.sum(difference ** 2, axis=-1), axis=-1),
            "consensus": np.mean(np.sum((parameters - average[..., None, :]) ** 2, axis=-1), axis=-1),
            "average_error": np.sum(average_difference ** 2, axis=-1),
            "excess_loss": 0.5 * np.einsum("...i,ij,...j->...", average_difference,
                                          self.hessians.mean(axis=0), average_difference),
        }
