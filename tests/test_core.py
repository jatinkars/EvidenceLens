import tempfile
import unittest
from pathlib import Path

import numpy as np

from evidencelens.cli import demo
from evidencelens.core import LocalIndex, build_indexes, maxsim, ward_levels


class RetrievalTests(unittest.TestCase):
    def test_checkpoint_flip(self):
        result = demo()["ranks"]
        self.assertEqual(result["1"]["first"], "A")
        self.assertEqual(result["2"]["first"], "B")
        self.assertAlmostEqual(result["1"]["scores"]["A"], 1)
        self.assertAlmostEqual(result["1"]["scores"]["B"], 0.8)
        self.assertAlmostEqual(result["2"]["scores"]["A"], 1 / np.sqrt(2))
        self.assertAlmostEqual(result["2"]["scores"]["B"], 0.8)

    def test_negative_best_match_not_clipped(self):
        self.assertAlmostEqual(maxsim([[1.0, 0.0]], [[-1.0, 0.0], [-0.2, 1.0]]), -0.2)

    def test_query_token_sum(self):
        self.assertAlmostEqual(maxsim(np.eye(2), np.eye(2)), 2)

    def test_exact_counts_with_tied_distances(self):
        x = np.tile([[1.0, 0.0]], (9, 1))
        out = ward_levels(x)
        self.assertEqual([len(out[f]) for f in (1, 2, 4)], [9, 4, 2])
        np.testing.assert_allclose(np.linalg.norm(out[4], axis=1), 1)

    def test_degenerate_antipodal_centroid(self):
        x = ward_levels([[1, 0], [-1, 0]], [2])[2]
        np.testing.assert_allclose(x, [[1, 0]])

    def test_invalid_padding(self):
        with self.assertRaises(ValueError):
            ward_levels([[0, 0], [1, 0]])

    def test_index_roundtrip_identity_size_and_ties(self):
        rows = [(dict(page_id=i, source="fixture.pdf", page=n), [[1.0, 0.0], [0.0, 1.0]])
                for n, i in enumerate(("z", "a"), 1)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "index"
            sizes = build_indexes(root, iter(rows), encoder={"model": "synthetic"})
            full = LocalIndex(root / "1x")
            self.assertEqual(sizes["1"], sum(p.stat().st_size for p in (root / "1x").rglob("*") if p.is_file()))
            self.assertLess(sizes["2"], sizes["1"])
            self.assertGreater(sizes["2"], sizes["1"] / 2)
            hits = full.search_vectors([[1.0, 0.0]])
            self.assertEqual([h["page_id"] for h in hits], ["a", "z"])
            self.assertEqual(hits[0]["page"], 2)
            with self.assertRaises(FileExistsError):
                build_indexes(root, iter(rows), encoder={})

    def test_failed_build_not_exposed(self):
        rows = [(dict(page_id="a", source="fixture.pdf", page=1), [[1.0, 0.0]])] * 2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "index"
            with self.assertRaises(ValueError):
                build_indexes(root, iter(rows), encoder={})
            self.assertFalse(root.exists())


if __name__ == "__main__":
    unittest.main()
