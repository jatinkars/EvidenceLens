import tempfile
import unittest
from pathlib import Path

import numpy as np

from evidencelens.core import build_indexes
from evidencelens.viewer import compare, load_variants


class ViewerTest(unittest.TestCase):
    def test_compare_reports_the_rank_flip_caused_by_pooling(self):
        # Page A holds one exact match among orthogonal rows; page B is uniformly "close".
        pages = [({"page_id": "A", "source": "a.pdf", "page": 1}, np.array([[1, 0], [0, 1]], np.float32)),
                 ({"page_id": "B", "source": "b.pdf", "page": 1}, np.array([[.8, .6], [.8, .6]], np.float32))]
        with tempfile.TemporaryDirectory() as temp:
            build_indexes(Path(temp) / "i", pages, encoder={"model": "synthetic"}, factors=(1, 2))
            variants = load_variants(Path(temp) / "i")
            result = compare(variants, np.array([[1, 0]], np.float32), k=1)
        self.assertEqual([h["page_id"] for h in result["hits"][1]], ["A"])
        self.assertEqual([h["page_id"] for h in result["hits"][2]], ["B"])
        self.assertEqual(result["identical_top_k"], {2: False})
        moves = {row["page_id"]: row["movement"][2] for row in result["rows"]}
        self.assertEqual(moves, {"A": "dropped", "B": "entered"})

    def test_requires_full_and_pooled_built_together(self):
        page = [({"page_id": "A", "source": "a.pdf", "page": 1}, np.eye(2, dtype=np.float32))]
        with tempfile.TemporaryDirectory() as temp:
            build_indexes(Path(temp) / "i", page, encoder={"model": "synthetic"}, factors=(2,))
            with self.assertRaises(ValueError):
                load_variants(Path(temp) / "i")


if __name__ == "__main__":
    unittest.main()
