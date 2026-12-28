import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aggregate import overlap
from evaluate import ROOT, estimate, read_counts, summarize
from model import rank

LINE = "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Nb8 d4 Nbd7"


class StudyTests(unittest.TestCase):
    def test_published_estimates(self):
        expected = json.loads((ROOT / "results.json").read_text())
        results = summarize()
        self.assertEqual(len(results), 30)
        for row, saved in zip(results, expected, strict=True):
            for key in saved:
                if isinstance(saved[key], float):
                    self.assertAlmostEqual(row[key], saved[key])
                else:
                    self.assertEqual(row[key], saved[key])
        self.assertEqual(sum(row["gap"] > 0 for row in results), 29)

    def test_pairing_preserves_constant_difference(self):
        result = estimate([(0, 1), (5, 6), (8, 9)])
        self.assertEqual((result["low"], result["high"]), (1, 1))

    def test_invalid_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            header = (ROOT / "histograms.csv").read_text().splitlines()[0]
            for bad in ["fixed,50,3,4,0,1", "fixed,50,3,0,16,1", "fixed,50,3,0,0,81"]:
                path.write_text(header + "\n" + bad)
                with self.assertRaises(ValueError):
                    read_counts(path)

    def test_overlap_ignores_order(self):
        rankings = np.array([[[[2, 8, 4]], [[4, 2, 3]]]])
        self.assertEqual(overlap(rankings, 3).item(), 2)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.games = rng.random((8, 6, 3, 785))
        self.games[..., 0] = 10
        self.colours = rng.integers(2, size=(8, 6))

    def test_self_exclusion(self):
        neighbours = rank(self.games, self.colours, k=7)
        for player, row in enumerate(neighbours):
            self.assertEqual(set(row), set(range(8)) - {player})

    def test_fixed_archive_is_independent_of_other_queries(self):
        archive = (self.games[:5, :2], np.eye(16))
        batch = rank(self.games[5:], self.colours[5:], 4, archive)
        single = rank(self.games[5:6], self.colours[5:6], 4, archive)
        np.testing.assert_array_equal(batch[:1], single)

    def test_zero_decisions(self):
        self.games[0] = 0
        with self.assertRaises(ValueError):
            rank(self.games, self.colours, 3)


@unittest.skipUnless((ROOT / "extract").exists(), "compile extract.cpp for replay tests")
class ReplayTests(unittest.TestCase):
    def test_both_colours_and_opening_cutoff(self):
        data = f"0 {LINE}\n1 {LINE}\n0 {' '.join(LINE.split()[:16])}\n"
        output = subprocess.check_output([ROOT / "extract"], input=data.encode())
        profiles = np.frombuffer(output, dtype=np.float32).reshape(3, 3, 785)
        np.testing.assert_array_equal(profiles[:, 0, 0], [2, 2, 0])
        self.assertFalse(profiles[:, 1:].any())
        self.assertFalse(profiles[2].any())


if __name__ == "__main__":
    unittest.main()
