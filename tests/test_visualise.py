import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from spidercat.visualise import load_circuit_metrics, visualise_circuit_heatmaps


class CircuitHeatmapTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        assets = patch("spidercat.utils.get_assets_dir", return_value=self.root)
        assets.start()
        self.addCleanup(assets.stop)
        circuits = self.root / "circuits"
        circuits.mkdir()
        (circuits / "cat_state_t1_n3_p1.stim").write_text("CX 0 1 0 2")
        (circuits / "cat_state_t1_n4_p2.stim").write_text("CX 0 3")
        (circuits / "cat_state_t2_n4_p1.stim").write_text(
            "H 0\nREPEAT 3 {\n CNOT 0 1 2 4\n}\n"
        )

    def test_counts_and_gaps(self):
        df = load_circuit_metrics(max_n=4, max_t=3).set_index(["n", "t"])
        self.assertEqual(len(df), 6)
        self.assertEqual(df.loc[3, 1].to_dict(), {"num_flags": 0, "num_cx": 2})
        self.assertEqual(df.loc[4, 2].to_dict(), {"num_flags": 1, "num_cx": 6})
        self.assertTrue(df.loc[4, 1].isna().all())
        self.assertTrue(df.loc[3, 3].isna().all())

    def test_both_pdfs_without_benchmarks(self):
        with patch("spidercat.visualise.get_plots_dir", return_value=self.root), \
                patch("spidercat.visualise.load_raw_simulation_df", side_effect=AssertionError):
            paths = visualise_circuit_heatmaps(max_n=4, max_t=3)
        self.assertEqual([p.name for p in paths], ["flag_heatmap.pdf", "cnot_heatmap.pdf"])
        for path in paths:
            self.assertTrue(path.read_bytes().startswith(b"%PDF"))
