import unittest

import networkx as nx
import numpy as np

from spidercat import build_graph_dem, compute_detector_kernel
from spidercat.fault_analysis import fold_mask


class SparseKernelTests(unittest.TestCase):
    def setUp(self):
        graph = nx.cycle_graph(5)
        graph.add_edge(1, 4)
        nx.set_node_attributes(graph, True, "is_mark")
        self.kernel = compute_detector_kernel(
            build_graph_dem(graph, nx.minimum_spanning_tree(graph))
        )
        self.rates = np.linspace(0.001, 0.15, self.kernel.dem.num_edges)

    def test_mask_selection_and_tail(self):
        dense = self.kernel.evaluate(self.rates)
        one = self.kernel.evaluate(self.rates, masks=[3, 3, 28])
        self.assertEqual(set(one.joint_probabilities), {3})
        self.assertAlmostEqual(one.conditional_probabilities[3], dense.conditional_probabilities[3])
        self.assertAlmostEqual(one.omitted_probability, 1 - dense.conditional_probabilities[3])
        for b in range(3):
            sparse = self.kernel.evaluate(self.rates, max_boundary_weight=b)
            for mask, p in sparse.joint_probabilities.items():
                self.assertLessEqual(mask.bit_count(), b)
                self.assertAlmostEqual(p, dense.joint_probabilities[mask])
            self.assertAlmostEqual(
                sparse.omitted_probability + sum(sparse.conditional_probabilities.values()), 1
            )
        self.assertEqual(len(sparse.joint_probabilities), 16)

    def test_atomic_cutoff_counts_each_accepted_support_once(self):
        for rates in [self.rates, np.round(self.rates * 6), np.full_like(self.rates, 0.5)]:
            full = self.kernel.evaluate(rates)
            for k in (0, 1, 4, len(rates)):
                expected = np.zeros(32)
                for support, mask in self.kernel.iter_faults():
                    if support.bit_count() <= k:
                        expected[fold_mask(mask, 5)] += np.prod(
                            [p if support >> i & 1 else 1 - p for i, p in enumerate(rates)]
                        )
                for limit in (None, 1):
                    result = self.kernel.evaluate(
                        rates, max_fault_weight=k, max_boundary_weight=limit
                    )
                    actual = [result.joint_probabilities.get(i, 0) for i in range(32)]
                    if limit is not None:
                        expected[[i for i in range(32) if i.bit_count() > limit]] = 0
                    np.testing.assert_allclose(actual, expected)
                    self.assertAlmostEqual(
                        result.acceptance_probability, full.acceptance_probability
                    )
                    self.assertAlmostEqual(
                        result.omitted_joint_probability,
                        full.acceptance_probability - expected.sum(),
                    )

    def test_zero_marks_and_rare_omission(self):
        graph = nx.empty_graph(1)
        single = compute_detector_kernel(build_graph_dem(graph, graph))
        self.assertEqual(single.evaluate(masks=[0]).joint_probabilities, {0: 1.0})
        result = self.kernel.evaluate(1e-20, max_fault_weight=0)
        self.assertAlmostEqual(result.omitted_probability / 5e-20, 1)

    def test_limits(self):
        for options in (
            {"masks": [-1]},
            {"masks": [32]},
            {"max_fault_weight": -1},
            {"masks": [], "max_boundary_weight": 0},
        ):
            with self.assertRaises(ValueError):
                self.kernel.evaluate(**options)
        with self.assertRaises(MemoryError):
            self.kernel.evaluate(max_fault_weight=4, max_search_entries=1)
        with self.assertRaises(MemoryError):
            self.kernel.evaluate(max_boundary_weight=1, max_classes=1)
