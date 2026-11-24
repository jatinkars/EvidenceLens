"""Secondary text baselines on the released ViDoRe OCR chunks: BM25 and BGE-M3 dense.

Pages are scored by their best chunk. These are this project's own runs with the
settings written into the result file; they are not the ColPali paper's numbers.
"""

import argparse
import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from .benchmark import retrieval_metrics
from .vidore import RELEASES, _load_judgments, _parquet

CHUNKS = {
    "docvqa": ("vidore/docvqa_test_subsampled_ocr_chunk", "7d6e367999e7f71d28d9360e5b8d44c3ff864f46",
               ("data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet")),
    "arxivqa": ("vidore/arxivqa_test_subsampled_ocr_chunk", "b5dc75a8675867caf3c0527976266a4d5370800c",
                ("data/test-00000-of-00001.parquet",)),
}
BGE_M3 = ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181")
K1, B = 1.2, 0.75
MAX_TOKENS = 512
MIN_THUMBNAIL_CORRELATION = 0.9


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _thumbnail(data):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        a = np.asarray(image.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float64).ravel()
    a -= a.mean()
    norm = np.linalg.norm(a)
    return a / norm if norm else a


def load_chunks(name):
    """Return non-empty chunks as (page_id, text) plus mapping statistics.

    The chunk release has no BEIR page IDs. Each chunk row carries its page's query,
    so candidates are that query's judged pages; the page image then picks and
    verifies the candidate. Relevance labels identify pages here and never enter a score.
    """
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import ParquetFile

    dataset, revision, queries, qrels = _load_judgments(name)
    by_text = {}
    for qid, text in queries.items():
        by_text.setdefault(text, set()).update(page for page, gain in qrels[qid].items() if gain > 0)
    beir = {}
    for batch in _parquet(dataset, revision, "corpus").iter_batches(batch_size=16):
        for row in batch.to_pylist():
            beir[str(row["corpus-id"])] = _thumbnail(row["image"]["bytes"])
    repo, chunk_revision, files = CHUNKS[name]
    page_of, correlations, chunks, empty, rows = {}, [], [], 0, 0
    for file in files:
        parquet = ParquetFile(hf_hub_download(repo, file, repo_type="dataset", revision=chunk_revision))
        for batch in parquet.iter_batches(batch_size=16, columns=["query", "image", "image_filename",
                                                                  "text_description"]):
            for row in batch.to_pylist():
                rows += 1
                key = row["image_filename"]
                if key not in page_of:
                    candidates = by_text.get(row["query"])
                    if not candidates:
                        raise ValueError(f"Chunk query is absent from the BEIR release: {row['query']!r}")
                    thumb = _thumbnail(row["image"]["bytes"])
                    score, page = max((float(thumb @ beir[c]), c) for c in candidates)
                    if score < MIN_THUMBNAIL_CORRELATION:
                        raise ValueError(f"Page image for {key} does not match BEIR page {page} ({score:.3f})")
                    page_of[key] = page
                    correlations.append(score)
                text = (row["text_description"] or "").strip()
                if text:
                    chunks.append((page_of[key], text))
                else:
                    empty += 1
    if len(set(page_of.values())) != len(page_of):
        raise ValueError("Two chunk pages mapped to one BEIR page")
    covered = {page for page, _ in chunks}
    stats = {"chunk_dataset": repo, "chunk_revision": chunk_revision, "chunk_rows": rows,
             "empty_chunks_dropped": empty, "indexed_chunks": len(chunks),
             "chunk_pages_mapped_to_beir": len(page_of), "beir_pages": len(beir),
             "beir_pages_with_no_indexed_text": len(beir) - len(covered),
             "page_mapping": "query text -> judged page(s), confirmed by 32x32 grayscale thumbnail correlation",
             "min_thumbnail_correlation": min(correlations), "page_score": "maximum over the page's chunks"}
    return dataset, revision, queries, qrels, chunks, stats


class BM25:
    """Okapi BM25 with the Lucene-style non-negative IDF; only matching pages are returned."""

    def __init__(self, chunks):
        self.pages = [page for page, _ in chunks]
        docs = [Counter(tokenize(text)) for _, text in chunks]
        self.length = np.array([sum(doc.values()) for doc in docs], dtype=np.float32)
        self.vocab = {term: i for i, term in enumerate(sorted({t for doc in docs for t in doc}))}
        postings = [[] for _ in self.vocab]
        for doc_id, doc in enumerate(docs):
            for term, tf in doc.items():
                postings[self.vocab[term]].append((doc_id, tf))
        self.indptr = np.cumsum([0] + [len(p) for p in postings]).astype(np.int32)
        self.docs = np.array([d for p in postings for d, _ in p], dtype=np.int32)
        self.tf = np.array([tf for p in postings for _, tf in p], dtype=np.uint16)

    def save(self, root):
        root.mkdir(parents=True)
        np.savez(root / "postings.npz", indptr=self.indptr, docs=self.docs, tf=self.tf, length=self.length)
        (root / "vocab.json").write_text(json.dumps({"k1": K1, "b": B, "terms": list(self.vocab),
                                                     "chunk_pages": self.pages}))
        return sum(p.stat().st_size for p in root.iterdir())

    def search(self, query, k=5):
        scores = np.zeros(len(self.pages), dtype=np.float64)
        n, mean = len(self.pages), float(self.length.mean())
        for term in set(tokenize(query)):
            t = self.vocab.get(term)
            if t is None:
                continue
            lo, hi = self.indptr[t], self.indptr[t + 1]
            docs, tf = self.docs[lo:hi], self.tf[lo:hi].astype(np.float64)
            idf = math.log(1 + (n - len(docs) + 0.5) / (len(docs) + 0.5))
            scores[docs] += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * self.length[docs] / mean))
        return _best_pages(self.pages, scores, k, positive_only=True)


def _best_pages(pages, scores, k, positive_only=False):
    best = {}
    for page, score in zip(pages, scores):
        if (score > 0 or not positive_only) and score > best.get(page, -math.inf):
            best[page] = float(score)
    return [page for page, _ in sorted(best.items(), key=lambda item: (-item[1], item[0]))[:k]]


class Dense:
    """BGE-M3 dense mode: L2-normalized [CLS] state, FP32 CPU inference, FP16 storage."""

    def __init__(self, threads=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        repo, revision = BGE_M3
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.model = AutoModel.from_pretrained(repo, revision=revision).eval()
        self.truncated = 0

    def encode(self, texts, batch=8, label=""):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        for start in range(0, len(order), batch):
            ids = order[start:start + batch]
            lengths = [len(x) for x in self.tokenizer([texts[i] for i in ids], truncation=False)["input_ids"]]
            self.truncated += sum(n > MAX_TOKENS for n in lengths)
            enc = self.tokenizer([texts[i] for i in ids], padding=True, truncation=True, max_length=MAX_TOKENS,
                                 return_tensors="pt")
            with self.torch.inference_mode():
                cls = self.model(**enc).last_hidden_state[:, 0]
                out[ids] = self.torch.nn.functional.normalize(cls, dim=-1).numpy()
            if label and (start // batch) % 20 == 0:
                print(f"{label}: {min(start + batch, len(order))}/{len(order)}", flush=True)
        return out


class DenseIndex:
    def __init__(self, pages, vectors):
        self.pages, self.vectors = pages, vectors.astype(np.float16)

    def save(self, root):
        root.mkdir(parents=True)
        np.save(root / "vectors.npy", self.vectors, allow_pickle=False)
        (root / "manifest.json").write_text(json.dumps({"model": BGE_M3[0], "revision": BGE_M3[1],
                                                        "chunk_pages": self.pages}))
        return sum(p.stat().st_size for p in root.iterdir())

    def search(self, query_vector, k=5):
        return _best_pages(self.pages, self.vectors.astype(np.float32) @ query_vector, k)


def _score(search, items, qrels, seed=511, samples=2000):
    """items: {query_id: search argument}. Timing covers search only, in a seeded random order."""
    ids = sorted(items)
    search(items[ids[0]])
    rows = {}
    rng = np.random.default_rng(seed)
    for qid in map(str, rng.permutation(ids)):
        start = perf_counter()
        ranking = search(items[qid])
        elapsed = (perf_counter() - start) * 1000
        ndcg, recall = retrieval_metrics(ranking, qrels[qid])
        rows[qid] = {"page_ids": ranking, "ndcg_at_5": ndcg, "recall_at_5": recall, "search_ms": elapsed}
    scores = np.array([rows[q]["ndcg_at_5"] for q in ids])
    rng = np.random.default_rng(seed)
    draws = [float(scores[rng.integers(len(ids), size=len(ids))].mean()) for _ in range(samples)]
    times = [rows[q]["search_ms"] for q in ids]
    return {"ndcg_at_5": float(scores.mean()),
            "ndcg_at_5_query_bootstrap_95pct": [float(x) for x in np.quantile(draws, [0.025, 0.975])],
            "recall_at_5": float(np.mean([rows[q]["recall_at_5"] for q in ids])),
            "median_search_ms": float(np.median(times)), "p95_search_ms": float(np.quantile(times, 0.95)),
            "by_query": {q: rows[q] for q in ids}}


def run(name, work, systems=("bm25", "bge-m3"), threads=None):
    dataset, revision, queries, qrels, chunks, stats = load_chunks(name)
    print(f"{name}: {stats}", flush=True)
    result = {"protocol": "evidencelens-text-baselines-v1", "dataset": dataset, "revision": revision,
              "query_count": len(queries), "candidate_count": stats["beir_pages"], "cutoff": 5,
              "chunks": stats, "latency_boundary": "search only; BGE-M3 query encoding is timed separately",
              "systems": {}}
    work = Path(work)
    if "bm25" in systems:
        index = BM25(chunks)
        size = index.save(work / name / "bm25")
        result["systems"]["bm25"] = {
            "settings": {"k1": K1, "b": B, "idf": "ln(1 + (N - df + 0.5) / (df + 0.5))",
                         "tokenizer": "lowercase [a-z0-9]+", "returns": "pages with a matching term only"},
            "index_bytes": size, "index_files": "postings.npz + vocab.json",
            **_score(index.search, queries, qrels)}
    if "bge-m3" in systems:
        from importlib.metadata import version

        model = Dense(threads)
        start = perf_counter()
        index = DenseIndex([page for page, _ in chunks], model.encode([text for _, text in chunks], label=name))
        chunk_seconds = perf_counter() - start
        truncated_chunks, model.truncated = model.truncated, 0
        size = index.save(work / name / "bge-m3")
        ids = sorted(queries)
        start = perf_counter()
        vectors = model.encode([queries[q] for q in ids])
        query_seconds = perf_counter() - start
        result["systems"]["bge-m3"] = {
            "settings": {"model": BGE_M3[0], "revision": BGE_M3[1], "mode": "dense, normalized [CLS]",
                         "max_tokens": MAX_TOKENS, "inference_dtype": "float32", "storage_dtype": "float16",
                         "runtime": {p: version(p) for p in ("torch", "transformers")}},
            "truncated_chunks": truncated_chunks, "truncated_queries": model.truncated,
            "chunk_encoding_seconds": chunk_seconds, "query_encoding_seconds_per_query": query_seconds / len(ids),
            "index_bytes": size, "index_files": "vectors.npy + manifest.json",
            **_score(index.search, dict(zip(ids, vectors)), qrels)}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=RELEASES)
    p.add_argument("--out", required=True, help="new results JSON path")
    p.add_argument("--work", default="baseline-indexes", help="new directory for the index files")
    p.add_argument("--systems", nargs="+", choices=("bm25", "bge-m3"), default=["bm25", "bge-m3"])
    p.add_argument("--threads", type=int)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        p.error("choose a new results path")
    result = run(a.dataset, a.work, a.systems, a.threads)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({s: {k: v for k, v in r.items() if k not in ("by_query", "settings")}
                      for s, r in result["systems"].items()}, indent=2))


if __name__ == "__main__":
    main()
