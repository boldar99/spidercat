import random
import unittest
from unittest.mock import patch

import networkx as nx

from spidercat import graphs_circular as circular
from spidercat.graphs_random import generate_3regular_graph_with_no_nonlocal_t_cut
from spidercat.markings import GraphMarker
from spidercat.nonlocal_cut import has_small_nonlocal_cut


class CircularGraphTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        random.seed(42)

    def assert_circular(self, graph, n, min_girth):
        self.assertIsNotNone(graph)
        self.assertEqual(set(graph), set(range(n)))
        self.assertTrue(all(graph.has_edge(i, (i + 1) % n) for i in graph))
        self.assertTrue(all(d == 3 for _, d in graph.degree()))
        self.assertGreaterEqual(nx.girth(graph), min_girth)

    def test_known_graphs_are_shared_and_fresh(self):
        for n, g in [(14, 6), (18, 6), (24, 7), (30, 8), (34, 8), (70, 10), (112, 11), (126, 12)]:
            with self.subTest(n=n), patch.object(circular, "_search_lcf", side_effect=AssertionError):
                expected = generate_3regular_graph_with_no_nonlocal_t_cut(n, g - 1)
                graph = circular.random_circular_graph_with_girth(n, g)
                self.assert_circular(graph, n, g)
                self.assertTrue(nx.utils.graphs_equal(graph, expected))
                graph.remove_edge(0, 1)
                other = circular.random_circular_cubic_graph_with_no_T_nonlocal_cut(n, g - 1)
                self.assertTrue(nx.utils.graphs_equal(other, expected))
                self.assertIsNone(circular.random_circular_graph_with_girth(n, g + 1))

    def test_girth_eight_gap(self):
        with patch.object(circular, "_search_lcf", side_effect=AssertionError):
            self.assertIsNone(circular.random_circular_graph_with_girth(32, 8))
        with patch("spidercat.graphs_random.generate_3_regular_high_girth", side_effect=AssertionError):
            self.assertIsNone(generate_3regular_graph_with_no_nonlocal_t_cut(32, 7))
        self.assertTrue(circular.graph_exists_with_girth(32, 7))

    def test_petersen_exception_and_small_graphs(self):
        self.assertIsNone(circular.random_circular_graph_with_girth(10, 5))
        self.assertIsNone(circular.random_circular_cubic_graph_with_no_T_nonlocal_cut(10, 4))
        for n, g in [(4, 2), (6, 4), (8, 4), (10, 4)]:
            with self.subTest(n=n):
                self.assert_circular(circular.random_circular_graph_with_girth(n, g), n, g)

    def test_even_threshold_path_construction(self):
        # Include both intact paths and paths split across the ring.
        for n, marks, t in [(60, 72, 4), (58, 52, 6), (110, 100, 6)]:
            with self.subTest(n=n, t=t):
                graph, hint = circular.circular_graph_with_unmarked_paths(n, marks, t)
                self.assert_circular(graph, n, t + 1)
                self.assertFalse(has_small_nonlocal_cut(graph, t))
                solution = GraphMarker(graph, num_marks=marks).find_solution(t, unmarked_hint=hint)
                self.assertEqual(sum(solution.values()), marks)
                self.assertEqual({tuple(sorted(e)) for e in hint}, {e for e, m in solution.items() if not m})

                forest = nx.Graph()
                forest.add_nodes_from(graph)
                forest.add_edges_from(hint)
                self.assertTrue(nx.is_forest(forest))
                sizes = {v: len(c) for c in nx.connected_components(forest) for v in c}
                s = t // 2 - 1
                self.assertEqual(set(sizes.values()), {s, s + 1})
                for u, v in graph.edges:
                    if sizes[u] == sizes[v] == s:
                        self.assertTrue(forest.has_edge(u, v))

    def test_periodic_search(self):
        for n, g in [(40, 8), (60, 9), (80, 10)]:
            with self.subTest(n=n), patch.object(nx, "LCF_graph", wraps=nx.LCF_graph) as build:
                graph = circular.random_circular_graph_with_girth(n, g, max_steps=5000)
                self.assert_circular(graph, n, g)
                self.assertGreater(build.call_args.args[2], 1)
                self.assertFalse(has_small_nonlocal_cut(graph, g - 1))

    def test_search_budget_and_unrestricted_fallback(self):
        with patch.object(circular, "_search_lcf", wraps=circular._search_lcf) as search:
            self.assertIsNone(circular.random_circular_graph_with_girth(12, 4, max_steps=0))
            search.assert_not_called()
            # A budget too small to split goes entirely to unrestricted search.
            self.assertIsNone(circular.random_circular_graph_with_girth(12, 4, max_steps=6))
            search.assert_called_once_with(12, 4, 12, 6)
        graph = circular.random_circular_graph_with_girth(12, 4, max_steps=10)
        self.assert_circular(graph, 12, 4)

    def test_cut_repair(self):
        graph = nx.LCF_graph(12, [3, 3, 4, -3, -3, 4, -4, 3, 3, -4, -3, -3], 1)
        self.assertTrue(has_small_nonlocal_cut(graph, 3))
        with (
            patch.object(circular, "random_circular_graph_with_girth", return_value=graph) as generate,
            patch.object(random, "sample", return_value=[(1, 4), (7, 10)]),
            patch.object(random, "random", return_value=0.75),
        ):
            result = circular.random_circular_cubic_graph_with_no_T_nonlocal_cut(12, 3, max_iter=2)
            generate.assert_called_once()
        self.assert_circular(result, 12, 4)
        self.assertFalse(has_small_nonlocal_cut(result, 3))

    def test_restart_when_swap_fails(self):
        bad = nx.LCF_graph(12, [3, 3, 4, -3, -3, 4, -4, 3, 3, -4, -3, -3], 1)
        good = nx.LCF_graph(12, [6], 12)
        with (
            patch.object(circular, "random_circular_graph_with_girth", side_effect=[bad, good]),
            patch.object(circular, "girth_non_decreasing_circular_double_edge_swap", return_value=0) as swap,
        ):
            result = circular.random_circular_cubic_graph_with_no_T_nonlocal_cut(12, 3, max_iter=2)
            swap.assert_called_once_with(bad, nswap=1)
        self.assertIs(result, good)
