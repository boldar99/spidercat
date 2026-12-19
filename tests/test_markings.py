import unittest
from unittest.mock import patch

import networkx as nx
from pysat.formula import CNF

from spidercat.graphs_known import known_cubic_graph
from spidercat.markings import GraphMarker, find_marking_property_violation
from spidercat.path_cover import match_path_ends_to_marked_edges
from spidercat.spanning_tree import build_trivial_spanning_forest
from spidercat.utils import load_solution_triplet


class GraphMarkerTests(unittest.TestCase):
    def test_small_t_preserves_direct_marking_order(self):
        graph = nx.complete_graph(4)
        with patch("spidercat.markings.Solver", side_effect=AssertionError):
            marks = GraphMarker(graph, num_marks=8).find_solution(2)
            self.assertEqual(list(marks.values()), [1, 1, 1, 1, 2, 2])
            marks = GraphMarker(graph, path_cover=[[0, 3]], num_marks=5).find_solution(3)
            self.assertEqual(marks, {e: int(e != (0, 3)) for e in graph.edges})
            self.assertIsNone(GraphMarker(graph, num_marks=13).find_solution(2))
            self.assertIsNone(GraphMarker(graph, num_marks=7).find_solution(3))

    def test_exact_count_and_unsat(self):
        graph = nx.petersen_graph()
        for t, maximum in [(4, 12), (5, 10), (6, 9), (7, 8)]:
            with self.subTest(t=t):
                for count in (0, maximum - 1, maximum):
                    marks = GraphMarker(graph, num_marks=count).find_solution(t)
                    self.assertEqual(set(marks), set(graph.edges))
                    self.assertEqual(sum(marks.values()), count)
                self.assertIsNone(GraphMarker(graph, num_marks=maximum + 1).find_solution(t))

    def test_infeasible_hint_does_not_rule_out_a_solution(self):
        graph = nx.petersen_graph()
        solution = GraphMarker(graph, num_marks=12).find_solution(4, unmarked_hint=list(graph.edges))
        self.assertEqual(sum(solution.values()), 12)
        self.assert_local_bounds(graph, solution, 4)

    def test_adjacent_path_ends_need_distinct_marks(self):
        graph = nx.complete_graph(4)
        paths = [[0, 1], [2, 3]]
        self.assertIsNone(GraphMarker(graph, paths, 1).find_solution(4))
        marks = GraphMarker(graph, paths, 2).find_solution(4)
        self.assertEqual(marks[1, 2] + marks[1, 3] + marks[0, 3], 2)

    def test_three_ends_cannot_share_two_marked_edges(self):
        graph = nx.petersen_graph()
        paths = [[9, 4, 0], [6, 1], [7, 5, 8, 3, 2]]
        self.assertIsNone(GraphMarker(graph, paths, num_marks=2).find_solution(4))
        marks = GraphMarker(graph, paths, num_marks=3).find_solution(4)
        matches = match_path_ends_to_marked_edges(graph, paths, marks)
        self.assertEqual(set(matches), {0, 1, 2})

    def test_balanced_split_of_cut_marks(self):
        graph = nx.circular_ladder_graph(3)
        # Two and three internal marks, plus three on the cut, can split 4:4.
        marks = {e: int(e != (0, 1)) for e in graph.edges}
        cut = find_marking_property_violation(graph, marks, 3)
        self.assertIn(cut, ({0, 1, 2}, {3, 4, 5}))
        self.assertIsNone(find_marking_property_violation(graph, marks, 2))

    def assert_local_bounds(self, graph, marks, t):
        # Independently check all connected vertex sets on these high-girth graphs.
        trees = {frozenset([v]) for v in graph}
        for size in range(2, t - 1):
            trees = {s | {v} for s in trees for u in s for v in graph[u] if v not in s}
            for tree in trees:
                touched = sum(m for (u, v), m in marks.items() if u in tree or v in tree)
                self.assertLessEqual(touched, size + 2, tree)

    def test_t7_circular_markings(self):
        for order, count in [(30, 24), (30, 25), (34, 27), (34, 28)]:
            with self.subTest(order=order, count=count):
                graph = known_cubic_graph(order, 8, circular=True)
                marker = GraphMarker(graph, num_marks=count)
                assumptions = marker._cycle_paths(3)
                self.assertEqual(len(assumptions), graph.number_of_edges() - count)
                marks = marker.find_solution(7)
                self.assertEqual(sum(marks.values()), count)
                self.assertEqual({e for e, m in marks.items() if not m}, set(assumptions))
                self.assert_local_bounds(graph, marks, 7)

    def test_large_threshold_forest_markings(self):
        for t, n, order in [(8, 54, 70), (9, 52, 70), (9, 100, 134)]:
            with self.subTest(t=t, n=n):
                graph = load_solution_triplet(n, t, 1)[0]
                self.assertEqual(len(graph), order)
                marker = GraphMarker(graph, num_marks=n)
                with patch.object(marker, "_solve_cnf", side_effect=AssertionError):
                    marks = marker.find_solution(t)
                self.assertEqual(sum(marks.values()), n)
                self.assert_local_bounds(graph, marks, t)

    def test_t6_girth_seven_witness_accepts_27_marks(self):
        graph = known_cubic_graph(30, 7, circular=True)
        self.assertEqual(nx.girth(graph), 7)
        marks = GraphMarker(graph, num_marks=27).find_solution(6)
        self.assertEqual(sum(marks.values()), 27)
        self.assert_local_bounds(graph, marks, 6)

    def test_valid_markings_can_have_an_isolated_vertex(self):
        for n, t in [(13, 5), (24, 6), (24, 7)]:
            with self.subTest(t=t):
                graph = load_solution_triplet(n, t, 1)[0]
                marker = GraphMarker(graph, num_marks=n)
                cnf = CNF()
                marker._add_cnf_t_4(cnf)
                marker._add_cnf_branches(cnf, t)
                # Force a vertex with all three edges marked. The old rules rejected it.
                u = next(iter(graph))
                for v in graph[u]:
                    cnf.append([marker._get_id(u, v)])
                marks = marker._solve_cnf(cnf, t)
                self.assertIsNotNone(marks)
                self.assertEqual(sum(marks.values()), n)
                self.assert_local_bounds(graph, marks, t)

    def test_local_cuts_and_spanning_forest(self):
        graph = load_solution_triplet(24, 7, 1)[0]
        for t, count in [(7, 24), (8, 20)]:
            with self.subTest(t=t):
                marks = GraphMarker(graph, num_marks=count).find_solution(t)
                self.assertEqual(sum(marks.values()), count)
                self.assert_local_bounds(graph, marks, t)
                forest = build_trivial_spanning_forest(graph, marks)
                unmarked = graph.copy()
                unmarked.remove_edges_from(e for e, marked in marks.items() if marked)
                self.assertEqual(nx.number_connected_components(forest), nx.number_connected_components(unmarked))
                self.assertFalse(any(forest.has_edge(*e) for e, marked in marks.items() if marked))
