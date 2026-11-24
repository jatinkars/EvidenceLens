import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evidencelens.benchmark import evaluate_cache, retrieval_metrics
from evidencelens.core import build_indexes
from evidencelens.resumable import restrict_qrels
from evidencelens.vidore import _join


class BenchmarkTests(unittest.TestCase):
    def test_restricted_pool_preserves_all_in_scope_judgments(self):
        qrels = {"1": {"a": 1, "b": 2, "z": 3}, "2": {"z": 2}, "3": {"b": 0}}
        self.assertEqual(restrict_qrels(qrels, {"a", "b"}), {"1": {"a": 1, "b": 2}})

    def test_pin_query_ids_not_duplicate_text_and_keep_multirelevance(self):
        query_rows = [{"query-id": 10, "query": "same"}, {"query-id": 20, "query": "same"}]
        grades = [{"query-id": i, "corpus-id": page, "score": 1} for i, page in [(10, 1), (10, 2), (20, 1)]]
        queries, qrels = _join(query_rows, grades)
        self.assertEqual(len(queries), 2)
        self.assertEqual(qrels["10"], {"1": 1, "2": 1})
        with self.assertRaises(ValueError):
            _join(query_rows, grades[:2])

    def test_metrics_multirelevant_grades_truncation(self):
        relevance = {"g1": 3, "g2": 1}
        self.assertEqual(retrieval_metrics(["g1", "g2"], relevance), (1, 1))
        n, r = retrieval_metrics(["g2", "b", "c", "d", "e", "g1"], relevance)
        self.assertAlmostEqual(n, 1 / (3 + 1 / np.log2(3)))
        self.assertEqual(r, 0.5)

    def test_paired_run_with_known_rank_flip_and_storage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            encoder = {"model": "synthetic"}
            pages = [(dict(page_id="A", page=1, source="toy"), [[1, 0], [0, 1]]),
                     (dict(page_id="B", page=2, source="toy"), [[0.8, 0.6], [0.8, 0.6]])]
            build_indexes(root / "index", pages, encoder=encoder)
            np.save(root / "q.npy", [[1, 0]])
            queries = root / "queries.json"
            protocol = dict(dataset="toy", revision="fixture", provenance="synthetic", encoder=encoder,
                            queries=[dict(query_id="q", vector_file="q.npy", qrels={"A": 1})])
            queries.write_text(json.dumps(protocol))
            result = evaluate_cache(root / "index", queries, bootstrap_samples=20)
            self.assertEqual(result["provenance"], "synthetic")
            self.assertEqual(result["candidate_count"], 2)
            pooled = result["variants"]["2"]
            self.assertEqual(pooled["by_query"]["q"]["page_ids"], ["B", "A"])
            self.assertAlmostEqual(pooled["relative_ndcg_at_5"], 1 / np.log2(3))
            self.assertFalse(pooled["meets_point_target"])
            protocol["queries"][0]["qrels"] = {"absent": 1}
            queries.write_text(json.dumps(protocol))
            with self.assertRaisesRegex(ValueError, "out-of-pool"):
                evaluate_cache(root / "index", queries)

    def test_shards_are_disjoint_complete_and_numeric(self):
        from evidencelens.resumable import shard_ids

        ids = [str(i) for i in range(23)]
        parts = [shard_ids(ids, i, 5) for i in range(5)]
        self.assertEqual(sorted(sum(parts, []), key=int), ids)
        self.assertEqual(parts[0][:3], ["0", "5", "10"])
        with self.assertRaises(ValueError):
            shard_ids(ids, 5, 5)

    def test_score_only_encoder_never_encodes(self):
        from evidencelens.resumable import CachedEncoder

        with self.assertRaisesRegex(RuntimeError, "missing"):
            CachedEncoder({"model": "x"}).query("anything")

    def test_change_audit_names_losses_and_gains_separately(self):
        from evidencelens.benchmark import change_audit, classify_change

        row = lambda ndcg, recall: {"ndcg_at_5": ndcg, "recall_at_5": recall, "page_ids": [], "relevant_ranks": {}}
        self.assertEqual(classify_change(row(1, 1), row(0, 0)), "lost")
        self.assertEqual(classify_change(row(0, 0), row(0.5, 1)), "gained")
        self.assertEqual(classify_change(row(1, 1), row(0.63, 1)), "pushed_down")
        self.assertEqual(classify_change(row(0.5, 1), row(1, 1)), "moved_up")
        self.assertEqual(classify_change(row(0, 0), row(0, 0)), "unchanged")
        full = {"a": row(1, 1), "b": row(0, 0), "c": row(1, 1)}
        pooled = {"a": row(0, 0), "b": row(1, 1), "c": row(1, 1)}
        audit = change_audit(full, pooled)
        self.assertEqual([x["query_id"] for x in audit["lost"]], ["a"])
        self.assertEqual([x["query_id"] for x in audit["gained"]], ["b"])
        self.assertEqual((audit["unchanged_count"], audit["full_missed_count"]), (1, 1))

    def test_paired_run_records_relevant_rank_and_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            encoder = {"model": "synthetic"}
            pages = [(dict(page_id="A", page=1, source="toy"), [[1, 0], [0, 1]]),
                     (dict(page_id="B", page=2, source="toy"), [[0.8, 0.6], [0.8, 0.6]])]
            build_indexes(root / "index", pages, encoder=encoder)
            np.save(root / "q.npy", [[1, 0]])
            queries = root / "queries.json"
            queries.write_text(json.dumps(dict(dataset="toy", revision="fixture", provenance="synthetic",
                                               encoder=encoder,
                                               queries=[dict(query_id="q", vector_file="q.npy", qrels={"A": 1})])))
            result = evaluate_cache(root / "index", queries, bootstrap_samples=20)
            self.assertEqual(result["variants"]["1"]["by_query"]["q"]["relevant_ranks"], {"A": 1})
            self.assertEqual(result["variants"]["2"]["by_query"]["q"]["relevant_ranks"], {"A": 2})
            audit = result["variants"]["2"]["change_audit_vs_full"]
            self.assertEqual([x["query_id"] for x in audit["pushed_down"]], ["q"])
            self.assertIsNone(result["variants"]["1"]["change_audit_vs_full"])
