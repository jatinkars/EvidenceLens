"""Pinned ViDoRe V1 BEIR-format audit and cache preparation."""

import io
import json
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import build_indexes
from .model import Encoder


RELEASES = {
    "docvqa": ("vidore/docvqa_test_subsampled_beir", "b4f7c5806d1f300e239aa21f4bac118768db4d5e"),
    "arxivqa": ("vidore/arxivqa_test_subsampled_beir", "4abc1ddbb7247b6bb1447227923c0b9ebef5dd49"),
}
DEFAULT_ADAPTER = "b5c6dd62125326e6f0b540c1f7b36e901cdc0a11"


def _parquet(dataset, revision, section):
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import ParquetFile

    file = hf_hub_download(dataset, f"{section}/test-00000-of-00001.parquet",
                           repo_type="dataset", revision=revision)
    return ParquetFile(file)


def _join(query_rows, qrel_rows):
    queries = {}
    qrels = {}
    for row in query_rows:
        key, text = str(row["query-id"]), row["query"]
        if key in queries or not isinstance(text, str) or not text.strip():
            raise ValueError(f"Duplicate ID or invalid query text: {key}")
        queries[key] = text
    for row in qrel_rows:
        query_id, page_id, score = str(row["query-id"]), str(row["corpus-id"]), row["score"]
        if query_id not in queries or type(score) is not int or score < 0:
            raise ValueError(f"Invalid qrel row: {row}")
        graded = qrels.setdefault(query_id, {})
        if page_id in graded:
            raise ValueError(f"Duplicate qrel for {query_id} and {page_id}")
        graded[page_id] = score
    if not queries or set(queries) != set(qrels) or not all(any(row.values()) for row in qrels.values()):
        raise ValueError("Missing query or no positive qrel after join")
    return queries, qrels


def _load_judgments(name):
    dataset, revision = RELEASES[name]
    queries, grades = _join(*(_parquet(dataset, revision, kind).read().to_pylist()
                              for kind in ("queries", "qrels")))
    return dataset, revision, queries, grades


def audit(name):
    dataset, revision, queries, qrels = _load_judgments(name)
    return {"dataset": dataset, "revision": revision, "query_rows": len(queries),
            "unique_query_texts": len(set(queries.values())),
            "qrels_rows": sum(map(len, qrels.values())),
            "queries_with_multiple_positive_qrels": sum(sum(gr > 0 for gr in row.values()) > 1 for row in qrels.values()),
            "distinct_positive_page_ids": len({pid for row in qrels.values() for pid, gr in row.items() if gr > 0}),
            "scope": "query/qrels join only; corpus membership checked during preparation"}


def _image_corpus(name, dataset, revision, qrels):
    corpus = _parquet(dataset, revision, "corpus")
    ordered = [str(row["corpus-id"]) for row in corpus.read(columns=["corpus-id"]).to_pylist()]
    pool = set(ordered)
    if len(ordered) != len(pool) or any(set(row) - pool for row in qrels.values()):
        raise ValueError(f"Invalid {name} corpus: repeated page IDs or out-of-pool qrel")
    return corpus, pool


def _image_rows(corpus):
    from PIL import Image

    for batch in corpus.iter_batches(batch_size=4, columns=["corpus-id", "image"]):
        for row in batch.to_pylist():
            pid, data = str(row["corpus-id"]), row["image"]["bytes"]
            if data is None:
                raise ValueError(f"No embedded image bytes for page ID {pid}")
            with Image.open(io.BytesIO(data)) as image:
                yield pid, image


def pilot(*, adapter_revision=DEFAULT_ADAPTER, device="auto", precision="auto"):
    """Encode a real page and one of its judged queries per dataset, without reporting quality."""
    from .core import maxsim, ward_levels

    encoder = Encoder(revision=adapter_revision, device=device, precision=precision)
    observations = {}
    for name in RELEASES:
        dataset, revision, queries, qrels = _load_judgments(name)
        corpus, pool = _image_corpus(name, dataset, revision, qrels)
        first = _image_rows(corpus)
        try:
            page_id, img = next(first)
            query_id = next(q for q in sorted(queries) if qrels[q].get(page_id, 0) > 0)
            t0 = perf_counter()
            doc = encoder.image(img)
            page_seconds = perf_counter() - t0
            t0 = perf_counter()
            query = encoder.query(queries[query_id])
            query_seconds = perf_counter() - t0
            levels = ward_levels(doc)
            observations[name] = {
                "dataset": dataset, "revision": revision, "query_count": len(queries),
                "corpus_count": len(pool), "page_id": page_id, "query_id": query_id,
                "image_encoding_seconds": page_seconds, "query_encoding_seconds": query_seconds,
                "page_vectors_by_factor": {str(f): len(v) for f, v in levels.items()},
                "query_vectors": len(query), "embedding_width": int(doc.shape[1]),
                "example_page_scores": {str(f): maxsim(query, v.astype(np.float16)) for f, v in levels.items()},
            }
            print(f"Encoded a real {name} page in {page_seconds:.2f}s and query in {query_seconds:.2f}s",
                  file=sys.stderr, flush=True)
        finally:
            first.close()
    return {"kind": "single_page_smoke_test_per_dataset_not_retrieval_benchmark", "device": encoder.device,
            "encoder": encoder.spec, "datasets": observations}


def prepare(name, out, *, adapter_revision=DEFAULT_ADAPTER, device="auto", precision="auto"):
    """Encode released images once, build all index budgets and cache query embeddings."""
    dataset, revision, queries, qrels = _load_judgments(name)
    outfile = Path(out)
    if outfile.exists():
        raise FileExistsError(f"Choose a new directory: {outfile}")
    outfile.parent.mkdir(parents=True, exist_ok=True)
    corpus, pool = _image_corpus(name, dataset, revision, qrels)
    encoder = Encoder(revision=adapter_revision, device=device, precision=precision)

    def pages():
        for pid, img in _image_rows(corpus):
            # The release defines page IDs, not stable original PDF page numbers.
            yield {"page_id": pid, "source": dataset, "page": 0}, encoder.image(img)

    with tempfile.TemporaryDirectory(prefix=".vidore-", dir=outfile.parent) as tmp:
        staged = Path(tmp) / "cache"
        staged.mkdir()
        sizes = build_indexes(staged / "indexes", pages(), encoder=encoder.spec)
        result = {"dataset": dataset, "revision": revision, "encoder": encoder.spec,
                  "provenance": "computed from pinned ViDoRe V1 BEIR release", "queries": []}
        for i, qid in enumerate(sorted(queries)):
            file = f"query-{i:06d}.npy"
            np.save(staged / file, encoder.query(queries[qid]), allow_pickle=False)
            result["queries"].append({"query_id": qid, "vector_file": file, "qrels": qrels[qid]})
        (staged / "queries.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        os.rename(staged, outfile)
    return {"dataset": dataset, "revision": revision, "candidate_count": len(pool), "query_count": len(queries),
            "index_bytes_by_factor": sizes, "cache": str(outfile)}
