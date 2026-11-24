"""Paired retrieval evaluation over a pinned cache of query embeddings."""

import json
import os
import platform
import re
import sys
from math import log2
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from .core import FACTORS, LocalIndex


def retrieval_metrics(ranked, relevance, k=5):
    """Use linear gains (trec_eval ndcg_cut) and binary positive-grade recall."""
    positive = {key: level for key, level in relevance.items() if level > 0}
    if not positive:
        raise ValueError("Each scored query needs at least one relevant page")
    if len(set(ranked)) != len(ranked):
        raise ValueError("A ranking cannot contain duplicate page IDs")
    gains = [positive.get(key, 0) for key in ranked[:k]]
    ideal = sorted(positive.values(), reverse=True)[:k]
    dcg = lambda values: sum(level / log2(rank + 2) for rank, level in enumerate(values))
    return dcg(gains) / dcg(ideal), sum(gain > 0 for gain in gains) / len(positive)


def classify_change(full, pooled):
    """Per-query verdict from top-five hits first, then nDCG@5. Losses and gains are never netted."""
    hit_full, hit_pooled = full["recall_at_5"] > 0, pooled["recall_at_5"] > 0
    if hit_full and not hit_pooled:
        return "lost"
    if hit_pooled and not hit_full:
        return "gained"
    delta = pooled["ndcg_at_5"] - full["ndcg_at_5"]
    if abs(delta) <= 1e-12:
        return "unchanged"
    return "pushed_down" if delta < 0 else "moved_up"


def change_audit(full_rows, pooled_rows):
    """Name every query whose verdict differs from unchanged; count the rest."""
    audit = {"lost": [], "gained": [], "pushed_down": [], "moved_up": [], "unchanged_count": 0,
             "full_missed_count": sum(row["recall_at_5"] == 0 for row in full_rows.values())}
    for query_id in sorted(full_rows):
        a, b = full_rows[query_id], pooled_rows[query_id]
        verdict = classify_change(a, b)
        if verdict == "unchanged":
            audit["unchanged_count"] += 1
            continue
        audit[verdict].append({
            "query_id": query_id, "ndcg_at_5_full": a["ndcg_at_5"], "ndcg_at_5_pooled": b["ndcg_at_5"],
            "relevant_ranks_full": a.get("relevant_ranks"), "relevant_ranks_pooled": b.get("relevant_ranks"),
            "top5_full": a["page_ids"], "top5_pooled": b["page_ids"],
        })
    return audit


def _paired_interval(full, pooled, samples, seed):
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        ids = rng.integers(len(full), size=len(full))
        a = float(full[ids].mean())
        if a > 0:
            draws.append(float(pooled[ids].mean()) / a)
    if not draws:
        return None, samples
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])], samples - len(draws)


DEPTH = 100  # ranks recorded for the audit; metrics still use the top five only


def evaluate_cache(root, query_manifest, *, bootstrap_samples=2000, seed=511, warmup=1):
    """Measure standalone indexes and score identical cached queries against each."""
    if bootstrap_samples < 1 or warmup < 0:
        raise ValueError("Require positive bootstrap sample count and nonnegative warmup")
    root, query_manifest = Path(root), Path(query_manifest)
    protocol = json.loads(query_manifest.read_text(encoding="utf-8"))
    for field in ("dataset", "revision", "provenance"):
        if not isinstance(protocol.get(field), str) or not protocol[field].strip():
            raise ValueError(f"Missing query-manifest {field}")
    indexes = {f: LocalIndex(root / f"{f}x") for f in FACTORS if (root / f"{f}x").is_dir()}
    if 1 not in indexes or 2 not in indexes:
        raise ValueError("Evaluation needs 1x and 2x indexes; 4x is optional")
    full = indexes[1]
    universe = sorted(p["page_id"] for p in full.pages)
    for f, index in indexes.items():
        if (index.factor != f or index.encoder != protocol["encoder"]
                or index.dimension != full.dimension
                or sorted(p["page_id"] for p in index.pages) != universe):
            raise ValueError(f"Encoder, dimensions, factors or candidate pools differ at {f}x")
    universe = set(universe)
    queries = {}
    for row in protocol["queries"]:
        query_id, file, qrels = row["query_id"], row["vector_file"], row["qrels"]
        if not isinstance(query_id, str) or not query_id or query_id in queries:
            raise ValueError(f"Invalid or duplicate query ID: {query_id!r}")
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.npy", file):
            raise ValueError(f"Invalid vector filename for {query_id!r}")
        if (not qrels or set(qrels) - universe or any(type(gain) is not int or gain < 0 for gain in qrels.values())
                or not any(qrels.values())):
            raise ValueError(f"Invalid qrels or out-of-pool judgments for {query_id!r}")
        queries[query_id] = (np.load(query_manifest.parent / file, allow_pickle=False), qrels)
    if not queries:
        raise ValueError("No queries to score")

    ids = sorted(queries)
    rng = np.random.default_rng(seed)
    for index in indexes.values():
        for j in range(warmup):
            index.search_vectors(queries[ids[j % len(ids)]][0])
    measured = {f: {} for f in indexes}
    for query_id in rng.permutation(ids):
        query_id = str(query_id)
        vectors, qrels = queries[query_id]
        for f in rng.permutation(list(indexes)):
            start = perf_counter()
            deep = [hit["page_id"] for hit in indexes[f].search_vectors(vectors, min(DEPTH, len(universe)))]
            elapsed = (perf_counter() - start) * 1000
            ranking = deep[:5]
            ndcg, recall = retrieval_metrics(ranking, qrels)
            ranks = {page: deep.index(page) + 1 if page in deep else None
                     for page, gain in sorted(qrels.items()) if gain > 0}
            measured[f][query_id] = {"page_ids": ranking, "ndcg_at_5": ndcg, "recall_at_5": recall,
                                     "relevant_ranks": ranks, "search_ms": elapsed}

    full_scores = np.array([measured[1][q]["ndcg_at_5"] for q in ids])
    full_mean, full_bytes = float(full_scores.mean()), full.index_bytes
    variant = {}
    for f, index in indexes.items():
        rows = [measured[f][query_id] for query_id in ids]
        scores = np.array([row["ndcg_at_5"] for row in rows])
        retention = float(scores.mean()) / full_mean if full_mean > 0 else None
        interval, skipped = _paired_interval(full_scores, scores, bootstrap_samples, seed)
        bytes_ = index.index_bytes
        raw_payload = sum(np.load(file, mmap_mode="r", allow_pickle=False).nbytes for file in index.files)
        times = [row["search_ms"] for row in rows]
        variant[str(f)] = {
            "ndcg_at_5": float(scores.mean()),
            "recall_at_5": float(np.mean([row["recall_at_5"] for row in rows])),
            "relative_ndcg_at_5": retention,
            "retention_query_bootstrap_95pct": interval,
            "bootstrap_draws_undefined": skipped,
            "index_bytes": bytes_,
            "raw_vector_payload_bytes": raw_payload,
            "relative_index_bytes": bytes_ / full_bytes,
            "median_search_ms": float(np.median(times)),
            "p95_search_ms": float(np.quantile(times, 0.95)),
            "meets_point_target": None if retention is None else retention >= 0.95 and 2 * bytes_ <= full_bytes,
            "meets_quality_target": None if retention is None else retention >= 0.95,
            "meets_byte_target": 2 * bytes_ <= full_bytes,
            "change_audit_vs_full": None if f == 1 else change_audit(measured[1], measured[f]),
            "by_query": dict(zip(ids, rows)),
        }
    return {
        "protocol": "evidencelens-paired-cache-v1",
        "dataset": protocol["dataset"],
        "revision": protocol["revision"],
        "provenance": protocol["provenance"],
        "encoder": protocol["encoder"],
        "cutoff": 5,
        "query_count": len(ids),
        "candidate_count": len(universe),
        "qrels_count": sum(len(queries[q][1]) for q in ids),
        "latency_boundary": "exact CPU search from disk-backed tensors; not query encoding; OS cache not flushed",
        "audit_rank_depth": DEPTH,
        "warmups_per_variant": warmup,
        "seed": seed,
        "bootstrap_samples": bootstrap_samples,
        "environment": {
            "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "thread_env": {key: os.environ.get(key) for key in
                           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        },
        "variants": variant,
    }
