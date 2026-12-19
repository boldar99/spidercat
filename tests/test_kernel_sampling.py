import unittest

import networkx as nx
import numpy as np

from spidercat import build_graph_dem, compute_detector_kernel


class SamplingTests(unittest.TestCase):
    def test_correlated_rows_and_tie_orientation(self):
        graph = nx.cycle_graph(4)
        nx.set_node_attributes(graph, True, "is_mark")
        kernel = compute_detector_kernel(build_graph_dem(graph, nx.minimum_spanning_tree(graph)))
        rates = np.linspace(0.02, 0.61, kernel.dem.num_edges)
        expected = kernel.evaluate(rates)
        self.assertAlmostEqual(
            kernel.acceptance_probability(rates), expected.acceptance_probability
        )
        rows = kernel.sample_accepted(rates, shots=100_000, batch_size=613, seed=2026)
        self.assertEqual(rows.shape, (100_000, 4))
        counts = np.bincount(rows @ (1 << np.arange(4)), minlength=16)
        np.testing.assert_allclose(
            counts / len(rows), expected.conditional_probabilities, atol=0.005
        )
        self.assertFalse(rows[rows.sum(axis=1) == 2, -1].any())

    def test_deterministic_assignments_and_zero_mass(self):
        graph = nx.cycle_graph(3)
        nx.set_node_attributes(graph, True, "is_mark")
        kernel = compute_detector_kernel(build_graph_dem(graph, nx.minimum_spanning_tree(graph)))
        with self.assertRaisesRegex(ValueError, "zero acceptance"):
            kernel.sample_accepted(1, shots=2)
        for support, _ in kernel.iter_faults():
            rates = [(support >> i) & 1 for i in range(kernel.dem.num_edges)]
            rows = kernel.sample_accepted(rates, shots=8, seed=10)
            expected = kernel.evaluate(rates).joint_probabilities.argmax()
            np.testing.assert_array_equal(rows @ np.array([1, 2, 4]), np.full(8, expected))

    def test_empty_graph_and_limits(self):
        graph = nx.empty_graph(1)
        kernel = compute_detector_kernel(build_graph_dem(graph, graph))
        self.assertEqual(kernel.sample_accepted(shots=0).shape, (0, 0))
        self.assertEqual(kernel.sample_accepted(shots=4).shape, (4, 0))
        with self.assertRaises(ValueError):
            kernel.sample_accepted(shots=1, batch_size=0)
