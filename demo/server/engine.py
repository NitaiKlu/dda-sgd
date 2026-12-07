"""Simulation loops for the demo.

``run_baseline`` mirrors ``dda-sgd/experiments/synthetic/run.py::simulate`` and
``run_dda`` mirrors ``dda-sgd/experiments/synthetic/dda_run.py::simulate_dda``
statement for statement. Every numerical update is a call into the original
code (``dsgd_step``, ``dat_sgd_step``, ``accelerated_gossip_step``,
``dda_sgd_update``, ``gossip_polynomials``, ``LeastSquares``). The only additions
are hooks: progress reports, cancellation, and per-node snapshots ("frames") for
the animation. tests/test_equivalence.py checks that the recorded histories equal
the originals' on the same seeds.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from dda_imports import (LeastSquares, accelerated_gossip_step, dat_sgd_step, dda_sgd_update,
                         dsgd_step, gossip_polynomials, paper_gossip_momentum,
                         paper_optimization_schedule, record_steps)

DIMENSION = 50
ITERATIONS = 100_000
RECORD_POINTS = 300


class Cancelled(Exception):
    pass


def build_problem(workers: int, heterogeneity: float, seed: int, dimension: int = DIMENSION):
    """Same seeding as the original runners: SeedSequence([seed, M, d]).spawn(3)."""
    data_seed, noise_seed, initial_seed = np.random.SeedSequence([seed, workers, dimension]).spawn(3)
    problem = LeastSquares.sample(workers, dimension, heterogeneity, np.random.default_rng(data_seed))
    initial = np.random.default_rng(initial_seed).normal(size=dimension)
    return problem, noise_seed, initial


def colour_direction(problem: LeastSquares) -> np.ndarray:
    """Unit vector along which node deviations are coloured.

    Workers disagree because their local optima x_sharp - delta_i differ, so we
    use the leading principal direction of the offsets delta_i.
    """
    offsets = problem.offsets - problem.offsets.mean(axis=0)
    if not np.any(offsets):
        vector = np.ones(offsets.shape[1])
    else:
        vector = np.linalg.svd(offsets, full_matrices=False)[2][0]
    return vector / np.linalg.norm(vector)


def problem_summary(problem: LeastSquares, initial: np.ndarray) -> dict:
    local = np.linalg.eigvalsh(problem.hessians)
    average = np.linalg.eigvalsh(problem.hessians.mean(axis=0))
    gradients_at_opt = np.einsum("mij,j->mi", problem.hessians, problem.optimum) - problem.linear
    zeta_star = float(np.sqrt(np.mean(np.sum((gradients_at_opt - gradients_at_opt.mean(0)) ** 2, axis=1))))
    return {"L_local": float(local.max()), "L": float(average.max()), "mu": float(average.min()),
            "R": float(np.linalg.norm(initial - problem.optimum)), "zeta_star": zeta_star,
            "initial_error": float(np.sum((initial - problem.optimum) ** 2))}


class Recorder:
    """Collects the original metrics plus per-node data at the recorded steps."""

    def __init__(self, problem, steps, rates, direction, on_frame=None):
        self.problem, self.steps, self.direction = problem, steps, direction
        self.history = {key: np.empty((len(rates), len(steps)))
                        for key in ("error", "consensus", "average_error", "excess_loss")}
        self.frames: list[dict] = []
        self.anim_frames: list[dict] = []
        self.on_frame = on_frame

    def __call__(self, state, cursor, active, extra=None):
        for key, values in self.problem.metrics(state).items():
            self.history[key][:, cursor] = np.where(active, values, np.inf)
        with np.errstate(all="ignore"):
            deviation = (state - state.mean(axis=-2, keepdims=True)) @ self.direction
            node_error = np.sum((state - self.problem.optimum) ** 2, axis=-1)
        frame = {"step": int(self.steps[cursor]),
                 "error": self.history["error"][:, cursor].copy(),
                 "consensus": self.history["consensus"][:, cursor].copy(),
                 "deviation": np.where(active[:, None], deviation, np.nan),
                 "node_error": np.where(active[:, None], node_error, np.nan)}
        if extra:
            frame.update(extra)
        frame["kind"] = "rec"
        self.frames.append(frame)
        if self.on_frame:
            self.on_frame(frame)

    def snapshot(self, state, step, active, kind, extra=None):
        """Animation-only frame (block ends, slow-motion block). Never touches the history."""
        with np.errstate(all="ignore"):
            metrics = self.problem.metrics(state)
            deviation = (state - state.mean(axis=-2, keepdims=True)) @ self.direction
            node_error = np.sum((state - self.problem.optimum) ** 2, axis=-1)
        frame = {"step": int(step), "kind": kind,
                 "error": np.where(active, metrics["error"], np.inf),
                 "consensus": np.where(active, metrics["consensus"], np.inf),
                 "deviation": np.where(active[:, None], deviation, np.nan),
                 "node_error": np.where(active[:, None], node_error, np.nan)}
        if extra:
            frame.update(extra)
        self.anim_frames.append(frame)
        if self.on_frame:
            self.on_frame(frame)


def _tick(step, iterations, on_progress, cancelled):
    if step % 500 == 0:
        if cancelled and cancelled():
            raise Cancelled()
        if on_progress:
            on_progress(step / iterations)


def run_baseline(problem, topology, learning_rates, noise_variance, iterations, steps, rng, *,
                 algorithm, initial_parameters, direction,
                 on_frame: Callable | None = None, on_progress: Callable | None = None,
                 cancelled: Callable | None = None) -> dict:
    """Mirror of run.simulate (DSGD or DAT-SGD)."""
    workers, dimension = problem.linear.shape
    initial = np.asarray(initial_parameters, dtype=float)
    parameters = np.broadcast_to(initial, (len(learning_rates), workers, dimension)).copy()
    latent = parameters.copy() if algorithm == "dat_sgd" else None
    rates = np.asarray(learning_rates)[:, None, None]
    active = np.ones(len(learning_rates), dtype=bool)
    diverged_at = np.full(len(learning_rates), -1, dtype=np.int64)
    record = Recorder(problem, steps, learning_rates, direction, on_frame)
    cursor = 0
    record(parameters, cursor, active)
    cursor += 1
    noise_scale = np.sqrt(noise_variance / dimension)
    for step in range(iterations):
        _tick(step, iterations, on_progress, cancelled)
        if not active.any():
            for values in record.history.values():
                values[:, cursor:] = np.inf
            break
        noise = rng.normal(size=(workers, dimension)) * noise_scale
        gradients = problem.gradient(parameters) + noise
        with np.errstate(over="ignore", invalid="ignore"):
            if algorithm == "dat_sgd":
                latent, parameters = dat_sgd_step(latent, parameters, gradients, rates, topology.mix, step)
            else:
                parameters = dsgd_step(parameters, gradients, rates, topology.mix, step)
        stable = np.all(np.isfinite(parameters) & (np.abs(parameters) <= 1e100), axis=(-2, -1))
        if latent is not None:
            stable &= np.all(np.isfinite(latent) & (np.abs(latent) <= 1e100), axis=(-2, -1))
        newly_diverged = active & ~stable
        diverged_at[newly_diverged] = step + 1
        active &= stable
        parameters[~active] = 0
        if latent is not None:
            latent[~active] = 0
        if cursor < len(steps) and step + 1 == steps[cursor]:
            record(parameters, cursor, active)
            cursor += 1
    if on_progress:
        on_progress(1.0)
    return dict(record.history, steps=steps, frames=record.frames, diverged_at=diverged_at,
                learning_rates=np.asarray(learning_rates))


def run_dda(problem, topology, learning_rates, noise_variance, iterations, steps, rng, *,
            block_length, initial_parameters, direction, optimization_momentum=.9,
            gossip_momentum=.9, gossip_stepsize=.5, gossip_backend="polynomial",
            momentum_schedule="constant", on_frame: Callable | None = None,
            on_progress: Callable | None = None, cancelled: Callable | None = None,
            animate: bool = False, spotlight_block: int = 2) -> dict:
    """Mirror of dda_run.simulate_dda (Algorithm 1, terminal block charged).

    With ``animate`` it additionally emits animation-only snapshots: the mixed copy
    X~_t at the end of every block ("end") and ~15 gossip stages of one block
    ("spot", for the slow-motion view). These reuse states the loop already
    computes (or the same cached block operators) and never enter the history,
    the divergence checks, or the returned arrays.
    """
    if iterations % block_length or iterations // block_length < 2:
        raise ValueError("B must divide the budget and leave at least one update")
    workers, dimension = problem.linear.shape
    initial = np.asarray(initial_parameters, dtype=float)
    primal = np.broadcast_to(initial, (len(learning_rates), workers, dimension)).copy()
    dual, query, previous_mixed = primal.copy(), primal.copy(), primal.copy()
    if momentum_schedule == "paper":
        gossip_momentum = paper_gossip_momentum(topology.spectral_gap())
    theta = 1 - optimization_momentum
    rate_scale = np.asarray(learning_rates)[:, None, None]
    dual_rates = rate_scale / theta
    active = np.ones(len(learning_rates), dtype=bool)
    diverged_at = np.full(len(learning_rates), -1, dtype=np.int64)
    record = Recorder(problem, steps, learning_rates, direction, on_frame)
    cursor = 0

    def check(*states, micro_step):
        nonlocal active
        stable = np.ones_like(active)
        for state in states:
            stable &= np.all(np.isfinite(state) & (np.abs(state) <= 1e100), axis=(-2, -1))
        diverged_at[active & ~stable] = micro_step
        active &= stable
        for state in states:
            state[~active] = 0

    record(primal, cursor, active, {"block": 0, "inner": 0})
    cursor += 1
    blocks = iterations // block_length
    spotlight_block = min(spotlight_block, blocks - 2)
    spot_points = sorted(set([0] + np.unique(np.geomspace(1, block_length, 14).astype(int)).tolist()))
    # At most ~600 block-end snapshots (log-spaced), always including the first and last block.
    end_blocks = set((np.unique(np.geomspace(1, blocks, 600).astype(int)) - 1).tolist()) | {0, blocks - 1}
    mixed = primal.copy()
    operators = (gossip_polynomials(topology, block_length, gossip_momentum, gossip_stepsize)
                 if gossip_backend == "polynomial" and block_length >= 16 else None)
    last_tick = -1
    for t in range(blocks):
        if (t * block_length) // 500 != last_tick:
            last_tick = (t * block_length) // 500
            _tick(last_tick * 500, iterations, on_progress, cancelled)
        if not active.any():
            for values in record.history.values():
                values[:, cursor:] = np.inf
            break
        noise = rng.normal(size=(block_length, workers, dimension)).mean(axis=0) * np.sqrt(noise_variance / dimension)
        gradients = problem.gradient(query) + noise
        current, previous = primal.copy(), primal.copy()
        with np.errstate(over="ignore", invalid="ignore"):
            safe_bound = 1e100 / np.sqrt(workers * dimension)
            if operators is not None and np.max(np.abs(primal)) < safe_bound:
                base = t * block_length
                end = base + block_length
                mean = primal.mean(axis=-2, keepdims=True)
                disagreement = primal - mean
                stages = [int(step - base) for step in steps[cursor:] if step <= end]
                if not stages or stages[-1] != block_length:
                    stages.append(block_length)
                for s in stages:
                    current = mean + operators[s] @ disagreement
                    check(current, micro_step=base + s)
                    if cursor < len(steps) and steps[cursor] == base + s:
                        record(current, cursor, active, {"block": t, "inner": s})
                        cursor += 1
                if animate and t == spotlight_block:
                    for s in spot_points:
                        record.snapshot(mean + operators[s] @ disagreement, base + s, active, "spot",
                                        {"block": t, "inner": s})
            else:
                if animate and t == spotlight_block:
                    record.snapshot(current, t * block_length, active, "spot", {"block": t, "inner": 0})
                for s in range(block_length):
                    micro = t * block_length + s
                    following = accelerated_gossip_step(current, previous, topology.mix, micro,
                                                         momentum=gossip_momentum, stepsize=gossip_stepsize)
                    previous, current = current, following
                    check(current, previous, micro_step=micro + 1)
                    if cursor < len(steps) and steps[cursor] == micro + 1:
                        record(current, cursor, active, {"block": t, "inner": s + 1})
                        cursor += 1
                    if animate and t == spotlight_block and s + 1 in spot_points:
                        record.snapshot(current, micro + 1, active, "spot", {"block": t, "inner": s + 1})
            if animate and t in end_blocks:
                record.snapshot(current, (t + 1) * block_length, active, "end", {"block": t, "inner": block_length})
            mixed = current
            if t < blocks - 1:
                if momentum_schedule == "paper":
                    theta_t, query_momentum, next_momentum = paper_optimization_schedule(t)
                    step_rates = rate_scale * (t + 2) / 2
                else:
                    theta_t, query_momentum = theta, 0 if t == 0 else optimization_momentum
                    next_momentum, step_rates = optimization_momentum, dual_rates
                primal, dual, query = dda_sgd_update(
                    primal, dual, mixed, previous_mixed, gradients, step_rates,
                    averaging_weight=theta_t, query_momentum=query_momentum,
                    next_query_momentum=next_momentum)
                previous_mixed = mixed.copy()
                check(primal, dual, query, previous_mixed, micro_step=(t + 1) * block_length)
        if cursor and steps[cursor - 1] == (t + 1) * block_length:
            for values in record.history.values():
                values[~active, cursor - 1] = np.inf
            record.frames[-1]["error"] = record.history["error"][:, cursor - 1].copy()
    if on_progress:
        on_progress(1.0)
    return dict(record.history, steps=steps, frames=record.frames, anim_frames=record.anim_frames,
                diverged_at=diverged_at,
                learning_rates=np.asarray(learning_rates), gossip_momentum_used=gossip_momentum,
                block_length=block_length)


def default_steps(iterations: int = ITERATIONS, points: int = RECORD_POINTS) -> np.ndarray:
    return record_steps(iterations, points)
