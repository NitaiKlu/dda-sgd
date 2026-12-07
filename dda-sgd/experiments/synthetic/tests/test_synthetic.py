import contextlib
import csv
import io
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.common.dsgd import dsgd_step
from experiments.common.dat_sgd import dat_sgd_step
from experiments.common.topologies import Topology
from experiments.synthetic.problem import LeastSquares
from experiments.synthetic.run import Config, record_steps, run, simulate


class TopologyTests(unittest.TestCase):
    def test_stochastic_weights_and_sparse_operator(self):
        rng = np.random.default_rng(3)
        for workers in (1, 4, 9, 25, 49, 100):
            values = rng.normal(size=(2, workers, 3))
            for name in ("ring", "torus", "torus_unique", "exponential", "static_exponential"):
                topology = Topology(name, workers)
                for step in range(topology.period):
                    matrix = topology.mix(np.eye(workers), step)
                    assert_allclose(matrix.sum(axis=0), 1, atol=1e-14)
                    assert_allclose(matrix.sum(axis=1), 1, atol=1e-14)
                    self.assertTrue((matrix >= 0).all())
                    assert_allclose(topology.mix(values, step), matrix @ values, atol=1e-14)
                    assert_allclose(topology.mix(values, step).mean(axis=-2), values.mean(axis=-2), atol=1e-14)
                    if name in ("ring", "torus", "torus_unique"):
                        assert_allclose(matrix, matrix.T)

    def test_static_exponential_multiple_trial_axes(self):
        values = np.random.default_rng(5).normal(size=(2, 3, 9, 5))
        topology = Topology("static_exponential", 9)
        expected = np.mean([np.roll(values, offset, axis=-2) for offset in (0, 1, 2, 4, 8)], axis=0)
        assert_allclose(topology.mix(values, 0), expected, atol=1e-14)
        assert_allclose(topology.mix(values, 15), expected, atol=1e-14)

    def test_exponential_schedule_and_exact_cycle(self):
        topology = Topology("exponential", 8)
        values = np.arange(8.0)[:, None]
        for step, offset in enumerate((1, 2, 4, 1)):
            assert_allclose(topology.mix(values, step), (values + np.roll(values, offset, axis=0)) / 2)
        for step in range(topology.period):
            values = topology.mix(values, step)
        assert_allclose(values, np.full((8, 1), 3.5))

    def test_small_torus_and_validation(self):
        assert_allclose(Topology("torus", 4).mix(np.eye(4), 0)[0], [0.2, 0.4, 0.4, 0])
        assert_allclose(Topology("torus_unique", 4).mix(np.eye(4), 0)[0], [1/3, 1/3, 1/3, 0])
        values = np.random.default_rng(4).normal(size=(2, 9, 5))
        assert_allclose(Topology("torus_unique", 9).mix(values, 0), Topology("torus", 9).mix(values, 0))
        with self.assertRaises(ValueError):
            Topology("torus", 8)
        with self.assertRaises(ValueError):
            Topology("ring", 0)


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.problem = LeastSquares.sample(9, 5, 1, np.random.default_rng(7))

    def test_gradient_against_residual_and_finite_difference(self):
        problem = self.problem
        parameters = np.random.default_rng(4).normal(size=(9, 5))
        residual = np.einsum("mij,mj->mi", problem.matrices, parameters) - problem.targets
        expected = np.einsum("mji,mj->mi", problem.matrices, residual)
        assert_allclose(problem.gradient(parameters), expected, atol=1e-13)
        direction = np.random.default_rng(5).normal(size=(9, 5))
        def loss(w):
            return 0.5 * np.sum((np.einsum("mij,mj->mi", problem.matrices, w) - problem.targets) ** 2)
        epsilon = 1e-5
        derivative = (loss(parameters + epsilon * direction) - loss(parameters - epsilon * direction)) / (2 * epsilon)
        assert_allclose(derivative, np.sum(expected * direction), rtol=1e-9)

    def test_true_optimum_and_metric_decomposition(self):
        problem = self.problem
        assert_allclose(problem.gradient(np.broadcast_to(problem.optimum, (9, 5))).mean(axis=0), 0, atol=1e-13)
        self.assertGreater(np.linalg.norm(problem.optimum - problem.reference), 0.01)
        homogeneous = LeastSquares.sample(9, 5, 0, np.random.default_rng(7))
        assert_allclose(homogeneous.optimum, homogeneous.reference, atol=1e-13)
        parameters = np.random.default_rng(4).normal(size=(3, 9, 5))
        metrics = problem.metrics(parameters)
        assert_allclose(metrics["error"], metrics["average_error"] + metrics["consensus"])
        average = parameters.mean(axis=1)
        def global_loss(w):
            residual = np.einsum("mij,...j->...mi", problem.matrices, w) - problem.targets
            return 0.5 * np.mean(np.sum(residual ** 2, axis=-1), axis=-1)
        assert_allclose(metrics["excess_loss"], global_loss(average) - global_loss(problem.optimum))

    def test_sgd_then_gossip(self):
        parameters = np.arange(18.0).reshape(9, 2)
        gradients = parameters ** 2
        original = parameters.copy()
        topology = Topology("ring", 9)
        assert_allclose(dsgd_step(parameters, gradients, 0.1, topology.mix, 0),
                        topology.mix(np.eye(9), 0) @ (parameters - 0.1 * gradients))
        assert_array_equal(parameters, original)

    def test_noise_free_homogeneous_convergence(self):
        problem = LeastSquares.sample(9, 5, 0, np.random.default_rng(8))
        result = simulate(problem, Topology("ring", 9), (0.01,), 0, 3000,
                          record_steps(3000, 30), np.random.default_rng(1))
        self.assertLess(result["error"][0, -1], 1e-10)

    def test_first_stochastic_update_uses_variance_per_dimension(self):
        problem = self.problem
        rates = (0.001, 0.01)
        noise = np.random.default_rng(6).normal(size=(9, 5)) * np.sqrt(10 / 5)
        expected = Topology("ring", 9).mix(np.asarray(rates)[:, None, None] * (problem.linear - noise), 0)
        result = simulate(problem, Topology("ring", 9), rates, 10, 1,
                          np.array([0, 1]), np.random.default_rng(6))
        assert_allclose(result["final_parameters"], expected, atol=1e-14)

    def test_trial_reproducibility_and_divergence_isolation(self):
        topology = Topology("exponential", 9)
        steps = record_steps(400, 20)
        batched = simulate(self.problem, topology, (0.001, 0.01, 100), 10, 400, steps, np.random.default_rng(6))
        for index, rate in enumerate((0.001, 0.01)):
            separate = simulate(self.problem, topology, (rate,), 10, 400, steps, np.random.default_rng(6))
            assert_allclose(batched["error"][index], separate["error"][0], atol=1e-14)
        self.assertGreater(batched["diverged_at"][2], 0)
        self.assertTrue(np.isinf(batched["error"][2, -1]))
        self.assertTrue(np.isnan(batched["final_parameters"][2]).all())

    def test_independent_worker_initialization_preserves_noise_stream(self):
        problem = self.problem
        initial = np.random.default_rng(9).normal(size=(9, 5))
        noise = np.random.default_rng(6).normal(size=(9, 5)) * np.sqrt(10 / 5)
        expected = Topology("ring", 9).mix(initial - .001 * (problem.gradient(initial) + noise), 0)
        result = simulate(problem, Topology("ring", 9), (.001,), 10, 1,
                          np.array([0, 1]), np.random.default_rng(6), initial_parameters=initial)
        assert_allclose(result["final_parameters"][0], expected, atol=1e-14)
        assert_allclose(result["error"][0, 0], problem.metrics(initial)["error"])

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "optional stationary diagnostic requires SciPy")
    def test_stationary_graph_limits_against_dense_affine_system(self):
        from experiments.synthetic.stationary_graphs import GraphHypothesis, stationary_cycle
        problem = LeastSquares.sample(9, 3, 1, np.random.default_rng(17))
        hessian = np.zeros((27, 27))
        for i, block in enumerate(problem.hessians):
            hessian[3*i:3*i+3, 3*i:3*i+3] = block
        drift = problem.gradient(np.broadcast_to(problem.optimum, (9, 3))).ravel()
        update = np.eye(27) - .01 * hessian
        for name in ("one_peer", "one_peer_floor", "one_peer_bidirectional", "static_directed", "static_symmetric", "cycle_gossip"):
            graph = GraphHypothesis(name, 9)
            transition, forcing = np.eye(27), np.zeros(27)
            for phase in range(graph.period):
                matrix = graph.mix(np.eye(9), phase)
                assert_allclose(matrix.sum(axis=0), 1)
                assert_allclose(matrix.sum(axis=1), 1)
                gossip = np.kron(matrix, np.eye(3))
                transition = gossip @ update @ transition
                forcing = gossip @ (update @ forcing - .01 * drift)
            expected = np.linalg.solve(np.eye(27) - transition, forcing).reshape(9, 3)
            phases, residual = stationary_cycle(problem, graph, .01)
            assert_allclose(phases[0], expected, rtol=1e-9, atol=1e-11)
            self.assertLess(residual, 1e-10)


class RunnerTests(unittest.TestCase):
    def test_three_seed_subsets_select_one_rate_by_mean_final_error(self):
        from experiments.synthetic.investigate_reproduction import seed_subsets
        final = np.array([[1., 9.], [1., 9.], [9., 1.], [9., 1.]])
        triples, selected, errors = seed_subsets(final)
        assert_array_equal(triples, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
        assert_array_equal(selected, [0, 0, 1, 1])
        assert_allclose(errors, np.full(4, 11/3))

    def test_selected_curve_uses_complete_dense_seed_group(self):
        from experiments.synthetic.compare_algorithms import selected_curve
        from experiments.synthetic.run import stem
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "trials").mkdir()
            (output / "curves_dense").mkdir()
            for seed in (0, 1):
                filename = stem(9, 1, 1, "ring", seed) + ".npz"
                np.savez(output / "trials" / filename, learning_rates=[.001], steps=[0, 10],
                         error=[[10 + seed, 1 + seed]])
                if seed == 0:
                    np.savez(output / "curves_dense" / filename, learning_rates=[.001], steps=[0, 5, 10],
                             error=[[10, 5, 1]])
            steps, errors = selected_curve(output, (9, "ring", 1, 1), .001, (0, 1))
            assert_array_equal(steps, [0, 10])
            assert_allclose(errors, [10.5, 1.5])
            np.savez(output / "curves_dense" / stem(9, 1, 1, "ring", 1),
                     learning_rates=[.001], steps=[0, 5, 10], error=[[11, 6, 2]])
            steps, errors = selected_curve(output, (9, "ring", 1, 1), .001, (0, 1))
            assert_array_equal(steps, [0, 5, 10])
            assert_allclose(errors, [10.5, 5.5, 1.5])

    def test_parallel_and_resume_match_serial(self):
        config = Config(dimension=5, iterations=20, workers=(4,), seeds=(0, 1),
                        noise_variances=(1,), heterogeneity_variances=(1,),
                        learning_rates=(0.001, 0.01), record_points=10)
        with tempfile.TemporaryDirectory() as temporary:
            serial, parallel = (Path(temporary) / name for name in ("serial", "parallel"))
            with contextlib.redirect_stdout(io.StringIO()):
                run(config, serial)
                run(config, parallel, jobs=2)
            for path in (serial / "trials").glob("*.npz"):
                with np.load(path) as first, np.load(parallel / "trials" / path.name) as second:
                    for key in first.files:
                        assert_allclose(first[key], second[key], atol=1e-13)
            timestamps = {path.name: path.stat().st_mtime_ns for path in (parallel / "trials").glob("*.npz")}
            with contextlib.redirect_stdout(io.StringIO()):
                run(config, parallel, jobs=2, resume=True)
            self.assertEqual(timestamps, {path.name: path.stat().st_mtime_ns for path in (parallel / "trials").glob("*.npz")})
            with self.assertRaises(ValueError):
                run(Config(dimension=7), parallel, jobs=2, resume=True)

    def test_artifacts_selection_and_configuration_validation(self):
        config = Config(dimension=5, iterations=30, workers=(4,), seeds=(0, 1),
                        noise_variances=(1,), heterogeneity_variances=(1,),
                        learning_rates=(0.001, 0.01), record_points=10)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            with contextlib.redirect_stdout(io.StringIO()):
                run(config, output)
            self.assertEqual(json.loads((output / "config.json").read_text())["config"]["dimension"], 5)
            with (output / "candidates.csv").open() as handle:
                candidates = list(csv.DictReader(handle))
            with (output / "summary.csv").open() as handle:
                summary = list(csv.DictReader(handle))
            self.assertEqual(len(candidates), 12)
            self.assertEqual(len(summary), 3)
            for row in summary:
                means = {rate: np.mean([float(candidate["final_error"]) for candidate in candidates
                         if candidate["topology"] == row["topology"] and float(candidate["learning_rate"]) == rate])
                         for rate in config.learning_rates}
                self.assertEqual(float(row["learning_rate"]), min(means, key=means.get))
                self.assertEqual(float(row["mean_final_error"]), min(means.values()))
            with np.load(output / candidates[0]["trial_file"]) as trial:
                self.assertEqual(trial["steps"][0], 0)
                self.assertEqual(trial["steps"][-1], config.iterations)
                self.assertEqual(trial["error"].shape, (2, len(trial["steps"])))
            with self.assertRaises(ValueError):
                run(config, output)
        for invalid in (Config(iterations=0), Config(learning_rates=(0,)),
                        Config(noise_variances=(float("nan"),)), Config(seeds=(-1,)),
                        Config(workers=(8,)), Config(workers=(4, 4))):
            with self.assertRaises(ValueError):
                invalid.validate()


class AnytimeTests(unittest.TestCase):
    def test_weighted_recurrence_and_both_gossip_states(self):
        rng = np.random.default_rng(10)
        w, x, g = (rng.normal(size=(2, 9, 4)) for _ in range(3))
        before = (w.copy(), x.copy(), g.copy())
        rate = np.array([0.01, 0.1])[:, None, None]
        matrix = Topology("ring", 9).mix(np.eye(9), 0)
        local_w = w - rate * 3 * g
        local_x = (2 * x + 3 * local_w) / 5
        next_w, next_x = dat_sgd_step(w, x, g, rate, Topology("ring", 9).mix, 2,
                                     weight=3, previous_weight_sum=2)
        assert_allclose(next_w, matrix @ local_w)
        assert_allclose(next_x, matrix @ local_x)
        assert_allclose(next_w.mean(axis=1), local_w.mean(axis=1))
        assert_allclose(next_x.mean(axis=1), local_x.mean(axis=1))
        for original, current in zip(before, (w, x, g)):
            assert_array_equal(original, current)
        first_w, first_x = dat_sgd_step(w, x, g, rate, Topology("ring", 9).mix, 0)
        assert_allclose(first_w, first_x)

    def test_full_simulation_against_independent_residual_loop(self):
        problem = LeastSquares.sample(9, 5, 1, np.random.default_rng(8))
        initial = np.random.default_rng(9).normal(size=(9, 5))
        for topology_name in ("ring", "exponential", "static_exponential"):
            topology = Topology(topology_name, 9)
            steps = np.arange(41)
            result = simulate(problem, topology, (0.001, 0.01), 10, 40, steps,
                              np.random.default_rng(11), algorithm="dat_sgd", initial_parameters=initial)
            for index, rate in enumerate((0.001, 0.01)):
                w = np.broadcast_to(initial, (9, 5)).copy()
                x = w.copy()
                rng = np.random.default_rng(11)
                for t in range(1, 41):
                    # Evaluate raw A^T(Ax-b), not the optimized Hessian implementation.
                    g = np.stack([a.T @ (a @ xi - b) for a, xi, b in zip(problem.matrices, x, problem.targets)])
                    g += rng.normal(size=(9, 5)) * np.sqrt(10 / 5)
                    local_w = w - rate * g
                    local_x = ((t - 1) * x + local_w) / t
                    matrix = topology.mix(np.eye(9), t - 1)
                    w, x = matrix @ local_w, matrix @ local_x
                    expected_error = np.mean([np.dot(xi - problem.optimum, xi - problem.optimum) for xi in x])
                    assert_allclose(result["error"][index, t], expected_error, rtol=1e-12)
                assert_allclose(result["final_parameters"][index], x, atol=1e-13)
                assert_allclose(result["final_latent_parameters"][index], w, atol=1e-13)

    def test_noise_free_anytime_converges_and_isolates_unstable_rate(self):
        problem = LeastSquares.sample(9, 5, 0, np.random.default_rng(8))
        result = simulate(problem, Topology("ring", 9), (0.01, 100), 0, 10_000,
                          record_steps(10_000, 30), np.random.default_rng(1), algorithm="dat_sgd")
        self.assertLess(result["error"][0, -1], 1e-4)
        self.assertGreater(result["diverged_at"][1], 0)
        self.assertTrue(np.isnan(result["final_latent_parameters"][1]).all())
        separate = simulate(problem, Topology("ring", 9), (0.01,), 0, 10_000,
                            record_steps(10_000, 30), np.random.default_rng(1), algorithm="dat_sgd")
        assert_allclose(result["error"][0], separate["error"][0], rtol=1e-12)

    def test_parallel_normal_initialization_and_resume_identity(self):
        config = Config(algorithm="dat_sgd", initialization="normal", dimension=5,
                        iterations=40, workers=(4,), seeds=(0, 1), topologies=("torus_unique",),
                        noise_variances=(1,), heterogeneity_variances=(1,),
                        learning_rates=(0.001, 0.01), record_points=10)
        with tempfile.TemporaryDirectory() as temporary:
            serial, parallel = (Path(temporary) / name for name in ("serial", "parallel"))
            with contextlib.redirect_stdout(io.StringIO()):
                run(config, serial)
                run(config, parallel, jobs=2)
                run(config, parallel, jobs=2, resume=True)
            for path in (serial / "trials").glob("*.npz"):
                with np.load(path) as first, np.load(parallel / "trials" / path.name) as second:
                    for key in first.files:
                        assert_allclose(first[key], second[key], atol=1e-13)
                    self.assertGreater(np.linalg.norm(first["initial_parameters"]), 0)
            from dataclasses import replace
            for changed in (replace(config, algorithm="dsgd"), replace(config, initialization="zeros")):
                with self.assertRaises(ValueError):
                    run(changed, parallel, resume=True)

    def test_dense_selected_rerun_matches_batched_sweep_and_resumes(self):
        from experiments.synthetic.record_selected import record
        from experiments.synthetic.compare_algorithms import validate_dense, validate_run
        config = Config(algorithm="dat_sgd", initialization="normal_local", dimension=5,
                        iterations=40, workers=(9,), seeds=(0, 1), topologies=("ring",),
                        noise_variances=(1,), heterogeneity_variances=(1,),
                        learning_rates=(0.001, 0.01), record_points=10)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            with contextlib.redirect_stdout(io.StringIO()):
                run(config, output)
                record(output, points=30, jobs=2)
            files = list((output / "curves_dense").glob("*.npz"))
            self.assertEqual(len(files), 2)
            timestamps = {path.name: path.stat().st_mtime_ns for path in files}
            for path in files:
                with np.load(path) as dense, np.load(output / "trials" / path.name) as original:
                    index = int(np.flatnonzero(original["learning_rates"] == dense["learning_rates"][0])[0])
                    positions = np.searchsorted(dense["steps"], original["steps"])
                    assert_array_equal(dense["steps"][positions], original["steps"])
                    assert_allclose(dense["error"][0, positions], original["error"][index], rtol=1e-12)
            with contextlib.redirect_stdout(io.StringIO()):
                record(output, points=30, jobs=2, resume=True)
            self.assertEqual(timestamps, {path.name: path.stat().st_mtime_ns for path in files})
            with self.assertRaises(ValueError):
                record(output, points=20, jobs=2, resume=True)
            metadata, summaries, _ = validate_run(output)
            self.assertEqual(validate_dense(output, metadata["config"], summaries)["verified_seed_trajectories"], 2)
            with np.load(files[0]) as saved:
                corrupted = {key: saved[key].copy() for key in saved.files}
            corrupted["final_latent_parameters"] += 1
            np.savez(files[0], **corrupted)
            with self.assertRaises(AssertionError):
                validate_dense(output, metadata["config"], summaries)


if __name__ == "__main__":
    unittest.main()
