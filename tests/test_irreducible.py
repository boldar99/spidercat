import unittest

import networkx as nx
import numpy as np

from spidercat import build_graph_dem, compute_detector_kernel
from spidercat.circuit_extraction import expand_graph_and_forest
from spidercat.spanning_tree import inject_root_nodes
from spidercat.utils import load_solution_triplet


class IrreducibleTests(unittest.TestCase):
    def test_proper_subset_definition(self):
        graph = nx.complete_graph(4)
        graph.add_edge(3, 4)
        nx.set_node_attributes(graph, True, "is_mark")
        for basis in ("nx", "fundamental"):
            dem = build_graph_dem(graph, nx.minimum_spanning_tree(graph), cycle_basis_mode=basis)
            kernel = compute_detector_kernel(dem)
            accepted = {s for s, _ in kernel.iter_faults() if s}
            expected = {s for s in accepted if not any(t != s and s & t == t for t in accepted)}
            plan = kernel.irreducible_faults()
            actual = {
                sum(1 << i for i in support)
                for group in plan.supports.values()
                for support in group
            }
            self.assertEqual(expected, actual)
            self.assertEqual(plan.num_supports, len(expected))
            self.assertEqual(kernel.irreducible_faults(max_fault_weight=0).num_supports, 0)
            with self.assertRaises(MemoryError):
                kernel.irreducible_faults(max_supports=1)

    def test_saved_graph_counts_and_excess_filter(self):
        g, f = expand_graph_and_forest(*load_solution_triplet(50, 5, 1))
        kernel = compute_detector_kernel(build_graph_dem(g, f, root=inject_root_nodes(g, f)))
        plan = kernel.irreducible_faults(max_fault_weight=6)
        self.assertEqual((plan.num_supports, plan.num_classes), (10642, 4068))
        filtered = kernel.irreducible_faults(max_fault_weight=6, max_excess_fault_weight=0)
        self.assertEqual(filtered.num_classes, 823)
        # Together these caps imply k <= 3, so no high-order search is needed.
        low = kernel.irreducible_faults(max_boundary_weight=3, max_excess_fault_weight=0)
        self.assertEqual(low.num_classes, 50)
        for mask, supports in filtered.supports.items():
            self.assertEqual(
                supports, [s for s in plan.supports[mask] if len(s) <= mask.bit_count()]
            )

    def test_product_rates_and_odd_parity(self):
        graph = nx.path_graph(2)
        nx.set_node_attributes(graph, True, "is_mark")
        kernel = compute_detector_kernel(build_graph_dem(graph, graph))
        plan = kernel.irreducible_faults(max_boundary_weight=1)
        self.assertEqual(plan.num_classes, 1)
        model = plan.evaluate([0.1, 0.2, 0.3])
        self.assertAlmostEqual(model.event_probabilities[1], (1 - 0.8 * 0.6 * 0.4) / 2)
        self.assertEqual(model.to_independent_stim_dem().num_errors, 1)

        graph = nx.cycle_graph(3)
        nx.set_node_attributes(graph, True, "is_mark")
        kernel = compute_detector_kernel(build_graph_dem(graph, nx.minimum_spanning_tree(graph)))
        plan = kernel.irreducible_faults()
        model = plan.evaluate([0.2] * 3 + [0] * 3)
        np.testing.assert_allclose(list(model.event_probabilities.values()), [0.04] * 3)
        self.assertEqual(plan.evaluate(0).to_independent_stim_dem().num_errors, 0)
