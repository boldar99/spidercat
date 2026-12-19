import unittest
from unittest.mock import patch

import networkx as nx

from spidercat.graphs_random import generate_3regular_graph_with_no_nonlocal_t_cut
from spidercat.nonlocal_cut import has_small_nonlocal_cut


class CageTests(unittest.TestCase):
    def test_cage_cut_thresholds(self):
        for n, girth in [(10, 5), (14, 6), (18, 6), (24, 7), (30, 8), (34, 8), (70, 10), (112, 11), (126, 12)]:
            with self.subTest(n=n):
                with patch("spidercat.graphs_random.generate_3_regular_high_girth") as search:
                    graph = generate_3regular_graph_with_no_nonlocal_t_cut(n, girth - 1)
                    search.assert_not_called()

                self.assertIsNone(generate_3regular_graph_with_no_nonlocal_t_cut(n, girth))
                self.assertEqual(len(graph), n)
                self.assertTrue(nx.is_connected(graph))
                self.assertTrue(all(d == 3 for _, d in graph.degree()))
                self.assertEqual(nx.girth(graph), girth)
                self.assertFalse(has_small_nonlocal_cut(graph, girth - 1))
                self.assertTrue(has_small_nonlocal_cut(graph, girth))
