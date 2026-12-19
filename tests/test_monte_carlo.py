import unittest

import networkx as nx
import stim

from spidercat import build_graph_dem, simulate_circuit, simulate_dem
from spidercat.simulate import SimulationInfo


class MonteCarloTests(unittest.TestCase):
    def test_dem_zero_trailing_observables_and_unfinished_batch(self):
        graph = nx.cycle_graph(4)
        nx.set_node_attributes(graph, True, "is_mark")
        dem = build_graph_dem(graph, nx.minimum_spanning_tree(graph))
        rates = [0] * dem.num_edges
        rates[dem.boundary_edge_indices[0]] = 1
        result = simulate_dem(dem, rates, shots=17, batch_size=4, seed=7)
        self.assertEqual((result.shots, result.accepted, result.failures), (17, 17, 17))
        self.assertEqual(result.weight_counts, {1: 17})
        rates[dem.non_tree_edge_indices[0]] = 1
        rejected = simulate_dem(dem, rates, shots=9)
        self.assertEqual(rejected.acceptance_probability, 0)
        self.assertIsNone(rejected.failure_probability)
        self.assertEqual(simulate_dem(dem, 0, shots=4).weight_counts, {0: 4})
        with self.assertRaises(ValueError):
            simulate_dem(dem, shots=10, batch_size=0)

    def test_circuit_threshold_and_fresh_shots(self):
        circuit = stim.Circuit("X 0 1\nM 0 1 2 3 4")
        info = SimulationInfo(circuit, "test", "spider-cat", 0, 0, 0, 5, 2, "Z")
        result = simulate_circuit(info, shots=13, batch_size=5)
        self.assertEqual(result.accepted, 13)
        self.assertEqual(result.weight_counts, {2: 13})
        self.assertEqual(result.failures, 0)
        self.assertEqual(simulate_circuit(info, shots=7, threshold=1).failures, 7)
        self.assertEqual(info.num_samples, 0)
