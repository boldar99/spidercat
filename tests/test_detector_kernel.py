"""Compare the graph kernel with the original detector and observable columns."""

import unittest

import networkx as nx
import numpy as np

from spidercat import build_graph_dem, compute_detector_kernel
from spidercat.circuit_extraction import expand_graph_and_forest
from spidercat.spanning_tree import inject_root_nodes
from spidercat.utils import load_solution_triplet


def exhaustive(dem, probabilities):
    """Independent reference over *all* edge subsets, including rejected ones."""
    accepted = {}
    joint = np.zeros(1 << dem.num_qubits)
    for faults in range(1 << dem.num_edges):
        detectors = boundary = 0
        mass = 1.0
        for i, p in enumerate(probabilities):
            if faults & (1 << i):
                detectors ^= dem.det_masks[i]
                boundary ^= dem.unfolded_obs_masks[i]
                mass *= p
            else:
                mass *= 1 - p
        if detectors == 0:
            accepted[faults] = boundary
            other = boundary ^ (len(joint) - 1)
            joint[min((boundary, other), key=lambda x: (x.bit_count(), x))] += mass
    return accepted, joint


class DetectorKernelTests(unittest.TestCase):
    def test_twelve_leg_spider_against_full_dem(self):
        graph, forest = expand_graph_and_forest(*load_solution_triplet(12, 2, 1))
        roots = inject_root_nodes(graph, forest)
        dem = build_graph_dem(graph, forest, roots)
        kernel = compute_detector_kernel(dem)
        self.assertEqual(kernel.dimension, 28)

        # An independent forward calculation keeps all eight detector syndromes.
        # Pack the detectors above the boundary bits, then take the zero row.
        indices = np.arange(1 << (dem.num_qubits + dem.num_detectors))
        for p in [np.full(dem.num_edges, 0.001), np.linspace(0, 0.25, dem.num_edges)]:
            mass = np.zeros(len(indices))
            mass[0] = 1
            for prob, detectors, marks in zip(p, dem.det_masks, dem.unfolded_obs_masks):
                flip = (detectors << dem.num_qubits) | marks
                mass = (1 - prob) * mass + prob * mass[indices ^ flip]
            expected = np.zeros(1 << dem.num_qubits)
            for i, value in enumerate(mass[:len(expected)]):
                other = i ^ (len(expected) - 1)
                expected[min((i, other), key=lambda x: (x.bit_count(), x))] += value
            result = kernel.evaluate(p)
            np.testing.assert_allclose(result.joint_probabilities, expected, rtol=1e-12, atol=0)

    def test_all_configurations_and_mass(self):
        # Two overlapping cycles, a bridge, an unmarked vertex and a split forest.
        graph = nx.Graph([(2, 7), (7, 11), (11, 2), (7, 16), (16, 11), (16, 21)])
        nx.set_node_attributes(graph, {v: True for v in [2, 7, 16, 21]}, "is_mark")
        forest = nx.Graph([(2, 7), (7, 11), (16, 21)])
        for mode in ("fundamental", "nx"):
            for root in (2, 11):
                with self.subTest(mode=mode, root=root):
                    dem = build_graph_dem(graph, forest, root, mode)
                    kernel = compute_detector_kernel(dem)
                    self.assertEqual(kernel.dimension, dem.num_edges - dem.num_detectors)
                    p = np.linspace(0.03, 0.87, dem.num_edges)
                    accepted, joint = exhaustive(dem, p)
                    pairs = list(kernel.iter_faults())
                    self.assertEqual(len(pairs), 1 << kernel.dimension)
                    self.assertEqual(dict(pairs), accepted)
                    for i, mask in enumerate(kernel.basis_masks):
                        self.assertEqual(accepted[mask], 1 << i if i < dem.num_qubits else 0)
                    result = kernel.evaluate(p)
                    self.assertEqual(result.mark_nodes, dem.mark_nodes)
                    np.testing.assert_allclose(result.joint_probabilities, joint)
                    self.assertAlmostEqual(result.acceptance_probability, joint.sum())
                    np.testing.assert_allclose(
                        result.conditional_probabilities, joint / joint.sum()
                    )

    def test_triangle_includes_overlaps_and_silent_faults(self):
        graph = nx.cycle_graph(3)
        graph.nodes[1]["is_mark"] = True
        dem = build_graph_dem(graph, nx.minimum_spanning_tree(graph), root=0)
        kernel = compute_detector_kernel(dem)
        # Exactly zero or two internal faults clear the only detector.
        # The two pairs containing (0,1) flip the mark. The third pair is silent.
        a, b, c = 0.1, 0.2, 0.3
        probs = {(1, 0): a, (0, 2): b, (1, 2): (0.1, 0.2), 1: 0.0}
        result = kernel.evaluate(probs)
        silent = (1 - a) * ((1 - b) * (1 - c) + b * c)
        flip = a * (b * (1 - c) + (1 - b) * c)
        np.testing.assert_allclose(result.joint_probabilities, [silent + flip, 0])
        self.assertEqual(dem.to_stim_dem(probs).num_errors, 3)

    def test_boundary_bits_and_complement_ties(self):
        graph = nx.path_graph(4)
        nx.set_node_attributes(graph, True, "is_mark")
        dem = build_graph_dem(graph, graph)
        kernel = compute_detector_kernel(dem)
        self.assertEqual(kernel.dimension, dem.num_edges)
        for original, canonical in [(0b1100, 3), (0b0011, 3), (0b0111, 8), (15, 0)]:
            p = np.zeros(dem.num_edges)
            for i, idx in enumerate(dem.boundary_edge_indices):
                p[idx] = (original >> i) & 1
            self.assertEqual(kernel.evaluate(p).joint_probabilities[canonical], 1)

    def test_no_marks_and_impossible_postselection(self):
        graph = nx.cycle_graph(3)
        kernel = compute_detector_kernel(build_graph_dem(graph, nx.minimum_spanning_tree(graph)))
        np.testing.assert_allclose(kernel.evaluate(0.5).joint_probabilities, [0.5])
        result = kernel.evaluate(1)
        self.assertEqual(result.acceptance_probability, 0)
        with self.assertRaisesRegex(ValueError, "zero acceptance"):
            _ = result.conditional_probabilities
        single = nx.empty_graph(1)
        empty = compute_detector_kernel(build_graph_dem(single, single))
        self.assertEqual(list(empty.iter_faults()), [(0, 0)])
        np.testing.assert_array_equal(empty.evaluate().joint_probabilities, [1])

    def test_independent_export_uses_conditional_masses(self):
        graph = nx.cycle_graph(3)
        nx.set_node_attributes(graph, True, "is_mark")
        kernel = compute_detector_kernel(build_graph_dem(graph, nx.minimum_spanning_tree(graph)))
        result = kernel.evaluate(0.5)
        exported = result.to_independent_stim_dem()
        self.assertEqual(exported.num_detectors, 0)
        self.assertEqual(exported.num_observables, 3)
        self.assertEqual(exported.num_errors, 3)
        for mask, event in zip((1, 2, 4), exported, strict=True):
            self.assertEqual(event.args_copy(), [1 / 4])
            self.assertEqual(sum(1 << t.val for t in event.targets_copy()), mask)
        quiet = kernel.evaluate(0).to_independent_stim_dem()
        self.assertEqual(quiet.num_errors, 0)
        self.assertEqual(quiet.num_observables, 3)

    def test_invalid_probabilities_and_size_limits(self):
        graph = nx.cycle_graph(4)
        graph.nodes[2]["is_mark"] = True
        kernel = compute_detector_kernel(build_graph_dem(graph, nx.minimum_spanning_tree(graph)))
        for invalid in [-0.1, 1.1, np.nan, np.inf, [0.1, 0.2]]:
            with self.assertRaises(ValueError):
                kernel.evaluate(invalid)
        with self.assertRaises(KeyError):
            kernel.evaluate({})
        with self.assertRaisesRegex(ValueError, "max_factor_bits"):
            kernel.evaluate(max_factor_bits=1)
        with self.assertRaisesRegex(ValueError, "Boundary table"):
            kernel.evaluate(max_factor_bits=0)


if __name__ == "__main__":
    unittest.main()
