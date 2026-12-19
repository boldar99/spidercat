import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import networkx as nx
import stim

from spidercat.circuit_extraction import cat_state_6, unflagged_cat
from spidercat.generate import cat_state_FT, init_circuits_folder, process_cell
from spidercat.graphs_known import known_cubic_graph
from spidercat.markings import GraphMarker
from spidercat.verify import verify_preparation


class VerificationTests(unittest.TestCase):
    def test_correct_ideal_state_can_still_spread(self):
        with self.assertRaisesRegex(ValueError, "Undetected spread at weight 1"):
            verify_preparation(unflagged_cat(4), 4, 1)

    def test_six_data_qubits_need_both_flags(self):
        circuit = cat_state_6()
        verify_preparation(circuit, 6, 10)
        with self.assertRaisesRegex(ValueError, "detector"):
            verify_preparation(circuit[:-1], 6, 10)

    def test_verify_cached_cell_without_json(self):
        with TemporaryDirectory() as folder, patch("spidercat.generate.get_assets_dir", return_value=Path(folder)):
            init_circuits_folder()
            path = Path(folder, "circuits/cat_state_t4_n4_p1.stim")
            unflagged_cat(4).to_file(path)
            with self.assertRaisesRegex(ValueError, "Undetected spread"):
                process_cell(4, 4, (1,), run_verification=True)

    def test_large_preparations(self):
        with TemporaryDirectory() as folder, patch("spidercat.generate.get_assets_dir", return_value=Path(folder)):
            init_circuits_folder()
            for t, n, flags in [(9, 52, 36), (10, 80, 57), (10, 100, 71), (11, 88, 64)]:
                with self.subTest(t=t, n=n):
                    circuit = cat_state_FT(n, t, (1,), replace=True)[1]
                    self.assertEqual(circuit.num_qubits - n, flags)
                    self.assertEqual(circuit.num_detectors, flags)
                    if n == 80:
                        verify_preparation(circuit, n, t)
                        with self.assertRaisesRegex(ValueError, "detector"):
                            verify_preparation(circuit[:-1], n, t)

    def test_even_threshold_rejects_adjacent_short_paths(self):
        graph = known_cubic_graph(140, 11, circular=True)
        marker = GraphMarker(graph, num_marks=100)
        paths = [4] * 10 + [5] * 20
        unmarked = []
        start = 0
        for size in paths:
            unmarked.extend((i, i+1) for i in range(start, start + size - 1))
            start += size
        self.assertIsNone(marker._forest_marking(unmarked, 10))

    def test_unsuccessful_construction_does_not_crash_worker(self):
        marker = GraphMarker(nx.petersen_graph(), num_marks=8)
        self.assertIsNone(marker.find_solution(11))
