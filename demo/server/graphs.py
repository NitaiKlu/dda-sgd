"""Gossip graphs for the demo.

Unedited ring and torus presets use the ORIGINAL ``Topology`` class from
``dda-sgd/experiments/common/topologies.py`` (np.roll arithmetic, weights 1/3
and 1/5).  Edited graphs and the extra presets (beyond the paper) use the
Metropolis-Hastings rule ``P_ij = 1 / (1 + max(deg_i, deg_j))``, which is
symmetric and doubly stochastic, and equals 1/3 on a ring and 1/5 on a torus.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from math import isqrt

import numpy as np

from dda_imports import Topology

PAPER_PRESETS = ("ring", "torus")


def preset_edges(preset: str, workers: int, seed: int = 0) -> list[tuple[int, int]]:
    """Undirected edge list (i < j) of a preset with ``workers`` nodes."""
    m = workers
    edges: set[tuple[int, int]] = set()

    def add(i: int, j: int) -> None:
        if i != j:
            edges.add((min(i, j), max(i, j)))

    if preset == "ring":
        for i in range(m):
            add(i, (i + 1) % m)
    elif preset == "path":
        for i in range(m - 1):
            add(i, i + 1)
    elif preset in ("torus", "grid"):
        rows, cols = grid_shape(preset, m)
        for r in range(rows):
            for c in range(cols):
                i = r * cols + c
                if preset == "torus" or c + 1 < cols:
                    add(i, r * cols + (c + 1) % cols)
                if preset == "torus" or r + 1 < rows:
                    add(i, ((r + 1) % rows) * cols + c)
    elif preset == "complete":
        for i in range(m):
            for j in range(i + 1, m):
                add(i, j)
    elif preset == "star":
        for i in range(1, m):
            add(0, i)
    elif preset == "random":
        # Random geometric graph in the unit square, re-drawn until connected.
        rng = np.random.default_rng(1000 + seed)
        radius = 1.6 * np.sqrt(np.log(max(m, 2)) / (np.pi * m)) + 0.02
        for _ in range(200):
            points = rng.random((m, 2))
            distances = np.linalg.norm(points[:, None] - points[None], axis=-1)
            candidate = {(i, j) for i in range(m) for j in range(i + 1, m) if distances[i, j] < radius}
            if is_connected(m, candidate):
                return sorted(candidate)
            radius *= 1.05
        raise ValueError("could not draw a connected random graph")
    else:
        raise ValueError(f"unknown preset {preset!r}")
    return sorted(edges)


def grid_shape(preset: str, workers: int) -> tuple[int, int]:
    side = isqrt(workers)
    if preset == "torus":
        if side * side != workers:
            raise ValueError("the torus needs a square number of nodes")
        return side, side
    rows = max(r for r in range(1, side + 1) if workers % r == 0)
    return rows, workers // rows


def is_connected(workers: int, edges) -> bool:
    if workers <= 1:
        return True
    neighbours = [[] for _ in range(workers)]
    for i, j in edges:
        neighbours[i].append(j)
        neighbours[j].append(i)
    seen, stack = {0}, [0]
    while stack:
        for j in neighbours[stack.pop()]:
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return len(seen) == workers


def metropolis_matrix(workers: int, edges) -> np.ndarray:
    degree = np.zeros(workers, dtype=int)
    for i, j in edges:
        degree[i] += 1
        degree[j] += 1
    matrix = np.zeros((workers, workers))
    for i, j in edges:
        weight = 1.0 / (1 + max(degree[i], degree[j]))
        matrix[i, j] = matrix[j, i] = weight
    matrix[np.diag_indices(workers)] = 1.0 - matrix.sum(axis=1)
    return matrix


@dataclass(frozen=True)
class GraphTopology:
    """Duck-typed stand-in for ``Topology`` (workers, mix, spectral_gap).

    Frozen and hashable so the original ``gossip_polynomials`` lru_cache accepts it.
    """

    name: str
    workers: int
    edges: tuple

    @cached_property
    def matrix(self) -> np.ndarray:
        return metropolis_matrix(self.workers, self.edges)

    def mix(self, values: np.ndarray, step: int) -> np.ndarray:
        if values.ndim < 2 or values.shape[-2] != self.workers:
            raise ValueError("Expected (..., workers, parameters) array")
        if self.workers == 1:
            return values.copy()
        return self.matrix @ values

    def spectral_gap(self) -> float:
        eigenvalues = np.linalg.eigvalsh(self.matrix)
        return float(1 - eigenvalues[-2])


def make_topology(preset: str, workers: int, edges, edited: bool):
    """Original Topology for unedited paper presets, Metropolis graph otherwise."""
    edges = tuple(sorted((min(i, j), max(i, j)) for i, j in edges))
    if not is_connected(workers, edges):
        raise ValueError("the network must be connected")
    if not edited and preset in PAPER_PRESETS:
        return Topology("ring" if preset == "ring" else "torus_unique", workers)
    return GraphTopology(preset + ("-edited" if edited else ""), workers, edges)


def gossip_matrix(topology) -> np.ndarray:
    return topology.mix(np.eye(topology.workers), 0)
