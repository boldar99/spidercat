"""The count axis must preserve both orientations until the final fold."""

import unittest

import networkx as nx
import numpy as np

from spidercat import build_graph_dem, compute_detector_kernel


class WeightTests(unittest.TestCase):
    def test_all_thresholds_against_dense(self):
        for n in range(2, 10):
            graph = nx.path_graph(n)
            graph.add_edge(0, n - 1)
            nx.set_node_attributes(graph, True, "is_mark")
            kernel = compute_detector_kernel(
                build_graph_dem(graph, nx.minimum_spanning_tree(graph))
            )
            rates = np.linspace(0.01, 0.99, kernel.dem.num_edges)
            dense = kernel.evaluate(rates).joint_probabilities
            expected = np.zeros(n // 2 + 1)
            for mask, p in enumerate(dense):
                if p:
                    expected[mask.bit_count()] += p
            histogram = kernel.weight_distribution(rates)
            np.testing.assert_allclose(histogram.joint_probabilities, expected)
            for t in range(n // 2 + 1):
                result = kernel.weight_distribution(rates, threshold=t)
                tail = expected[t + 1 :].sum()
                np.testing.assert_allclose(
                    result.joint_probabilities, np.r_[expected[: t + 1], tail]
                )
                self.assertAlmostEqual(
                    kernel.failure_probability(rates, threshold=t), tail / expected.sum()
                )
                with self.assertRaises(ValueError):
                    result.probability_above(t + 1)

    def test_rare_tail_survives_roundoff_and_guard(self):
        graph = nx.path_graph(8)
        nx.set_node_attributes(graph, True, "is_mark")
        kernel = compute_detector_kernel(build_graph_dem(graph, graph))
        p = 1e-9
        rates = [0] * 7 + [p] * 8
        needed = kernel.factor_bytes(threshold=3)
        with self.assertRaises(MemoryError):
            kernel.weight_distribution(rates, threshold=3, max_factor_bytes=needed - 1)
        actual = kernel.failure_probability(rates, threshold=3, max_factor_bytes=needed)
        self.assertAlmostEqual(actual / (70 * p**4 * (1 - p) ** 4), 1)
        with self.assertRaises(ValueError):
            kernel.weight_distribution(rates, threshold=-1)

    def test_no_output_and_impossible_acceptance(self):
        graph = nx.cycle_graph(3)
        kernel = compute_detector_kernel(build_graph_dem(graph, nx.minimum_spanning_tree(graph)))
        np.testing.assert_allclose(kernel.weight_distribution(0.5).joint_probabilities, [0.5])
        with self.assertRaisesRegex(ValueError, "zero acceptance"):
            kernel.failure_probability(1, threshold=0)

    def test_large_output_can_be_planned_without_allocation(self):
        graph = nx.path_graph(80)
        nx.set_node_attributes(graph, True, "is_mark")
        kernel = compute_detector_kernel(build_graph_dem(graph, graph))
        self.assertGreaterEqual(kernel.dense_factor_bytes(), 8 << 80)
        self.assertLess(kernel.factor_bytes(threshold=3), 1024)
        with self.assertRaisesRegex(ValueError, "max_factor_bits"):
            kernel.evaluate()
        weights = kernel.weight_distribution(threshold=3)
        self.assertAlmostEqual(weights.acceptance_probability, 1)
