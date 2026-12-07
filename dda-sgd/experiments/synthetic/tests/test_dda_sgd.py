import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.common.dda_sgd import (accelerated_gossip_step, dda_sgd_update,
                                        paper_gossip_momentum, paper_optimization_schedule)
from experiments.common.topologies import Topology
from experiments.synthetic.dda_run import DDAConfig, run, simulate_dda
from experiments.synthetic.problem import LeastSquares
from experiments.synthetic.validate_dda import evaluate


class DDATests(unittest.TestCase):
    def test_accelerated_gossip_dense_recurrence_and_mean(self):
        rng = np.random.default_rng(1)
        for name in ("ring", "torus", "torus_unique"):
            topology = Topology(name, 9)
            matrix = topology.mix(np.eye(9), 0)
            current, previous = rng.normal(size=(2, 9, 3)), rng.normal(size=(2, 9, 3))
            extrapolated = 1.9 * current - .9 * previous
            actual = accelerated_gossip_step(current, previous, topology.mix, 0)
            assert_allclose(actual, .5 * (extrapolated + matrix @ extrapolated), atol=1e-14)
            assert_allclose(actual.mean(axis=-2), extrapolated.mean(axis=-2), atol=1e-14)
            start = current.copy()
            previous = current.copy()
            for step in range(200):
                following = accelerated_gossip_step(current, previous, topology.mix, step)
                previous, current = current, following
            assert_allclose(current, np.broadcast_to(start.mean(axis=-2, keepdims=True), current.shape), atol=1e-5)

    def test_fixed_theta_preserves_optimization_momentum_identity(self):
        primal = np.array([[[2.]]])
        dual = primal.copy()
        mixed_old = primal.copy()
        displacement = np.zeros_like(primal)
        for step, gradient in enumerate((1., -2., 3., .5)):
            old = primal.copy()
            primal, dual, query = dda_sgd_update(primal, dual, old, mixed_old,
                np.full_like(primal, gradient), .07 / .1, averaging_weight=.1,
                query_momentum=0 if step == 0 else .9, next_query_momentum=.9)
            assert_allclose(primal - old, .9 * displacement - .07 * gradient, atol=1e-14)
            assert_allclose(query, old + (0 if step == 0 else 1.71) * (old - mixed_old))
            displacement, mixed_old = primal - old, old

    def test_paper_momenta_match_the_theorem_schedule(self):
        previous_theta = 1.
        for step in range(30):
            theta, query, nxt = paper_optimization_schedule(step)
            if step == 0:
                self.assertEqual((theta, query, nxt), (1., 0., 0.))
            else:
                assert_allclose(query, theta * (1 - previous_theta) / previous_theta)
                assert_allclose(query, (step - 1) / (step + 2))
            previous_theta = theta
        ring = Topology("ring", 100)
        gap = (2 / 3) * (1 - np.cos(2 * np.pi / 100))
        assert_allclose(ring.spectral_gap(), gap, rtol=1e-10)
        beta = paper_gossip_momentum(gap)
        assert_allclose(beta, (1 - np.sqrt(gap / 2)) / (1 + np.sqrt(gap / 2)))
        self.assertGreater(beta, .9)
        problem = LeastSquares.sample(4, 3, 0, np.random.default_rng(1))
        result = simulate_dda(problem, Topology("exponential", 4), (.001,), 0., 8,
                              np.array([0, 8]), np.random.default_rng(2), block_length=4,
                              initial_parameters=np.zeros(3), momentum_schedule="paper")
        self.assertEqual(str(result["momentum_schedule"]), "paper")
        assert_allclose(float(result["gossip_momentum_used"]),
                        paper_gossip_momentum(Topology("exponential", 4).spectral_gap()))
        self.assertTrue(np.isfinite(result["final_parameters"]).all())

    def test_cached_gossip_matches_full_explicit_long_block_simulation(self):
        problem = LeastSquares.sample(9, 3, 1, np.random.default_rng(4))
        for b in (16, 100, 500, 1000, 10000):
            budget = max(2000, 2 * b)
            steps = np.unique(np.r_[0, np.arange(1, budget + 1, 7), budget])
            kwargs = dict(block_length=b, initial_parameters=np.array([.4, -1., .2]))
            explicit = simulate_dda(problem, Topology("ring", 9), (.0001, .001, 100.), 1.,
                                    budget, steps, np.random.default_rng(7), **kwargs)
            cached = simulate_dda(problem, Topology("ring", 9), (.0001, .001, 100.), 1.,
                                  budget, steps, np.random.default_rng(7), gossip_backend="polynomial", **kwargs)
            assert_array_equal(cached["diverged_at"], explicit["diverged_at"])
            for metric in ("error", "average_error", "consensus", "excess_loss"):
                assert_allclose(cached[metric], explicit[metric], rtol=1e-7, atol=1e-10)
            for state in ("final_parameters", "final_primal_parameters", "final_dual_parameters", "final_query_parameters"):
                assert_allclose(cached[state], explicit[state], rtol=1e-9, atol=1e-10)

    def test_literal_manuscript_loop_and_noise_budget(self):
        problem = LeastSquares.sample(4, 3, 1, np.random.default_rng(3))
        initial = np.array([.4, -1., .2])
        topology = Topology("ring", 4)
        matrix = topology.mix(np.eye(4), 0)
        rates, budget = (.001, .01), 24
        noise = np.random.default_rng(7).normal(size=(budget, 4, 3)) * np.sqrt(10 / 3)
        for b in (1, 4, 12):
            result = simulate_dda(problem, topology, rates, 10, budget, np.arange(budget + 1),
                np.random.default_rng(7), block_length=b, initial_parameters=initial)
            for index, rate in enumerate(rates):
                x = np.broadcast_to(initial, (4, 3)).copy()
                z, q, old_mixed = x.copy(), x.copy(), x.copy()
                trajectory = [problem.metrics(x)["error"]]
                for t in range(budget // b):
                    y, old_y, gradient = x.copy(), x.copy(), np.zeros_like(x)
                    for s in range(b):
                        # Residual gradients at the fixed Q_t, not at X_t or Y_t.
                        residual = np.einsum("mij,mj->mi", problem.matrices, q) - problem.targets
                        exact = np.einsum("mji,mj->mi", problem.matrices, residual)
                        gradient += (exact + noise[t * b + s]) / b
                        v = y + .9 * (y - old_y)
                        old_y, y = y, .5 * v + .5 * (matrix @ v)
                        trajectory.append(problem.metrics(y)["error"])
                    if t < budget // b - 1:
                        q = y + (0 if t == 0 else 1.71) * (y - old_mixed)
                        z = z - (rate / .1) * gradient
                        x = .9 * x + .1 * z
                        old_mixed = y.copy()
                assert_allclose(result["final_parameters"][index], y, atol=2e-13)
                assert_allclose(result["final_primal_parameters"][index], x, atol=2e-13)
                assert_allclose(result["final_dual_parameters"][index], z, atol=2e-13)
                assert_allclose(result["final_query_parameters"][index], q, atol=2e-13)
                assert_allclose(result["error"][index], trajectory, atol=2e-13)
            self.assertEqual(result["communication_rounds"], budget)
            self.assertEqual(result["gradient_samples_per_worker"], budget)
            self.assertEqual(result["used_gradient_samples_per_worker"], budget - b)
            assert_allclose(result["error"], result["average_error"] + result["consensus"], atol=1e-13)
        used_rng = np.random.default_rng(7)
        simulate_dda(problem, topology, rates, 10, budget, np.array([0, budget]), used_rng,
                     block_length=4, initial_parameters=initial)
        expected_rng = np.random.default_rng(7)
        expected_rng.normal(size=(budget, 4, 3))
        self.assertEqual(used_rng.bit_generator.state, expected_rng.bit_generator.state)

    def test_divergence_isolation_and_noise_free_convergence(self):
        # Identical local objectives isolate optimization from signed gossip
        # polynomials, which can destabilize short blocks even without noise.
        single = LeastSquares.sample(1, 3, 0, np.random.default_rng(4))
        problem = LeastSquares(*(np.repeat(value, 4, axis=0)
                    if key in ("matrices", "targets", "offsets", "hessians", "linear") else value
                    for key, value in vars(single).items()))
        initial = np.ones(3)
        topology = Topology("ring", 4)
        result = simulate_dda(problem, topology, (.001, 100.), 0, 2000, np.array([0, 100, 2000]),
            np.random.default_rng(7), block_length=4, initial_parameters=initial)
        separate = simulate_dda(problem, topology, (.001,), 0, 2000, np.array([0, 100, 2000]),
            np.random.default_rng(7), block_length=4, initial_parameters=initial)
        assert_allclose(result["error"][0], separate["error"][0], atol=1e-13)
        self.assertLess(result["error"][0, -1], result["error"][0, 0] / 1000)
        self.assertGreater(result["diverged_at"][1], 0)
        self.assertTrue(np.isnan(result["final_parameters"][1]).all())
        self.assertTrue(np.isinf(result["error"][1, -1]))

    def test_resume_selection_and_configuration_guards(self):
        config = DDAConfig(dimension=3, iterations=24, workers=(4,), topologies=("ring",),
            noise_variances=(1,), heterogeneity_variances=(1,), seeds=(0, 1),
            block_lengths=(1, 4), learning_rates=(.001, .01), record_points=10)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            with contextlib.redirect_stdout(io.StringIO()):
                run(config, output)
                before = (output / "summary.csv").read_bytes()
                run(config, output, resume=True)
            self.assertEqual(before, (output / "summary.csv").read_bytes())
            with (output / "candidates.csv").open() as handle:
                candidates = list(csv.DictReader(handle))
            with (output / "summary.csv").open() as handle:
                selected = next(csv.DictReader(handle))
            pairs = [(b, rate) for b in config.block_lengths for rate in config.learning_rates]
            means = [np.mean([float(row["final_error"]) for row in candidates
                     if int(row["block_length"]) == b and float(row["learning_rate"]) == rate]) for b, rate in pairs]
            self.assertEqual((int(selected["block_length"]), float(selected["learning_rate"])), pairs[int(np.argmin(means))])
            self.assertEqual(len(candidates), 8)
            metadata = json.loads((output / "config.json").read_text())
            self.assertEqual(metadata["theta"], 1 - .9)
            with self.assertRaises(ValueError):
                run(config, output)
            other = Path(temporary) / "reused"
            with contextlib.redirect_stdout(io.StringIO()):
                run(config, other, gossip_backend="polynomial", reuse_runs=(output,))
                run(config, other, resume=True, gossip_backend="polynomial")
            self.assertEqual(before, (other / "summary.csv").read_bytes())
            self.assertEqual(len(json.loads((other / "config.json").read_text())["reused_trials"]), 4)
            with self.assertRaises(ValueError):
                run(config, other, resume=True)
        for config in (DDAConfig(topologies=("static_exponential",)), DDAConfig(initialization="normal_local"),
                       DDAConfig(block_lengths=(64,)), DDAConfig(gossip_momentum=1)):
            with self.assertRaises(ValueError):
                config.validate()
        DDAConfig(topologies=("exponential",)).validate()
        with self.assertRaises(ValueError):
            simulate_dda(LeastSquares.sample(4, 2, 0, np.random.default_rng(0)), Topology("exponential", 4),
                         (.01,), 0., 4, np.array([0, 4]), np.random.default_rng(1), block_length=2,
                         initial_parameters=np.zeros(2), gossip_backend="polynomial")

    def test_frozen_parameters_on_new_paired_seed_and_cache(self):
        config = dict(vars(DDAConfig(dimension=3, iterations=24, workers=(4,),
                      topologies=("ring",), block_lengths=(4,), learning_rates=(.001,),
                      seeds=(0, 1, 2))))
        selected = {algorithm: {"learning_rate": .001, "block_length": 4}
                    for algorithm in ("dsgd", "dat_sgd", "dda_sgd")}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "trials").mkdir()
            task = config, (4, "ring", 1., 1.), 3, selected, output
            rows = evaluate(task)
            self.assertEqual(rows, evaluate(task))
            self.assertEqual(len(rows), 3)
            sources = [np.load(output / row["trial_file"]) for row in rows]
            try:
                for source in sources[1:]:
                    assert_array_equal(source["initial_parameters"], sources[0]["initial_parameters"])
                    assert_array_equal(source["optimum"], sources[0]["optimum"])
            finally:
                for source in sources:
                    source.close()
            selected["dsgd"]["learning_rate"] = .002
            with self.assertRaises(AssertionError):
                evaluate(task)


if __name__ == "__main__":
    unittest.main()
