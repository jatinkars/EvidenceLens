import tempfile
import unittest
from pathlib import Path

import numpy as np

from evidencelens.baselines import BM25, DenseIndex, _best_pages, _score, tokenize


class BaselineTests(unittest.TestCase):
    def test_bm25_scores_pages_by_best_chunk_and_skips_non_matches(self):
        chunks = [("p1", "Dividend payout 2012"), ("p1", "unrelated footer"), ("p2", "payout ratio table"),
                  ("p3", "nothing relevant here")]
        index = BM25(chunks)
        self.assertEqual(tokenize("Pay-out, 2012!"), ["pay", "out", "2012"])
        self.assertEqual(index.search("dividend payout in 2012"), ["p1", "p2"])
        self.assertEqual(index.search("zebra"), [])
        with tempfile.TemporaryDirectory() as temp:
            self.assertGreater(index.save(Path(temp) / "bm25"), 0)

    def test_dense_index_uses_max_chunk_and_stable_ties(self):
        index = DenseIndex(["b", "a", "a"], np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32))
        self.assertEqual(index.search(np.array([1, 0], dtype=np.float32)), ["a", "b"])
        self.assertEqual(_best_pages(["x", "y"], [0.0, -1.0], 5, positive_only=True), [])

    def test_score_reports_metrics_per_query(self):
        index = BM25([("p1", "alpha"), ("p2", "beta")])
        result = _score(index.search, {"1": "alpha", "2": "gamma"}, {"1": {"p1": 1}, "2": {"p2": 1}}, samples=10)
        self.assertEqual(result["ndcg_at_5"], 0.5)
        self.assertEqual(result["by_query"]["2"]["page_ids"], [])


if __name__ == "__main__":
    unittest.main()
