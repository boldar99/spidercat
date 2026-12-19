import unittest

import networkx as nx
import numpy as np

from spidercat import compute_boundary_fault_table


class FaultPolynomialTests(unittest.TestCase):
    def test_matrix_and_marginals_against_explicit_sets(self):
        graph = nx.path_graph(8)
        nx.set_node_attributes(graph, True, "is_mark")
        table = compute_boundary_fault_table(graph, graph, L=4)
        weights = np.arange(1, table.dem.num_edges + 1)
        batch = np.stack([weights, weights * 2])
        for include in (True, False):
            expected = np.zeros((2, 4, 4), dtype=int)
            for b in range(1, 5):
                for support in table.get_fault_sets(b, as_indices=True):
                    if not include and any(i in table.dem.boundary_edge_indices for i in support):
                        continue
                    expected[:, b - 1, len(support) - 1] += np.prod(batch[:, support], axis=1)
            actual = table.evaluate_polynomial_matrix(batch, include_boundary_faults=include)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_allclose(
                table.evaluate_polynomial_matrix(weights, include), expected[0]
            )
            if include:
                np.testing.assert_array_equal(
                    table.evaluate_polynomial(batch), expected.sum(axis=2)
                )
                np.testing.assert_array_equal(
                    table.evaluate_polynomial(batch, "fault_weight"), expected.sum(axis=1)
                )
