"""Exact dot-product MaxSim, Euclidean Ward pooling, and a small local index."""

import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage


FACTORS = (1, 2, 4)
FORMAT = "evidencelens-local-v1"


def _matrix(value):
    a = np.asarray(value, dtype=np.float32)
    if a.ndim != 2 or not all(a.shape) or not np.isfinite(a).all():
        raise ValueError("Expected a finite, nonempty [tokens, dimensions] matrix")
    return a


def ward_levels(vectors, factors=FACTORS):
    """Cut one Euclidean Ward tree at the requested target counts.

    Leaves are original rows; means weight all original rows equally.
    A degenerate zero mean falls back to that cluster's first original row.
    """
    x = _matrix(vectors)
    factors = tuple(dict.fromkeys(factors))
    if not factors or any(type(f) is not int or f not in FACTORS for f in factors):
        raise ValueError(f"Supported factors: {FACTORS}")
    if np.any(np.linalg.norm(x, axis=1) <= 1e-12):
        raise ValueError("Mask padded/zero rows before Ward pooling")
    tree = linkage(x, method="ward", metric="euclidean") if len(x) > 1 and any(f > 1 for f in factors) else None
    result = {}
    for factor in factors:
        n = max(1, len(x) // factor)
        if n == len(x):
            result[factor] = x
            continue
        groups = cut_tree(tree, n_clusters=[n]).ravel()
        centroids = np.zeros((n, x.shape[1]), np.float64)
        np.add.at(centroids, groups, x)
        centroids /= np.bincount(groups, minlength=n)[:, None]
        norms = np.linalg.norm(centroids, axis=1)
        for group in np.flatnonzero(norms <= 1e-12):
            centroids[group] = x[np.flatnonzero(groups == group)[0]]
        result[factor] = (centroids / np.linalg.norm(centroids, axis=1)[:, None]).astype(np.float32)
    return result


def maxsim(query, page):
    """Do not pad document rows with zeros: a real maximum can be negative."""
    q, d = _matrix(query), _matrix(page)
    if q.shape[1] != d.shape[1]:
        raise ValueError("Query and page dimensions differ")
    return float((q @ d.T).max(axis=1).sum())


def build_indexes(root, pages, *, encoder, factors=FACTORS):
    """Write separate factor directories from one iterator of (metadata, vectors)."""
    factors = tuple(dict.fromkeys(factors))
    if not factors or any(type(f) is not int or f not in FACTORS for f in factors):
        raise ValueError(f"Supported factors: {FACTORS}")
    root = Path(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        raise FileExistsError(f"Choose a new index directory: {root}")
    with tempfile.TemporaryDirectory(prefix=".evidencelens-", dir=root.parent) as staging:
        dest = Path(staging) / "index"
        metadata = []
        seen = set()
        dimension = None
        for f in factors:
            (dest / f"{f}x" / "vectors").mkdir(parents=True)
        for info, raw in pages:
            page_id = str(info["page_id"])
            if not page_id or page_id in seen:
                raise ValueError(f"Missing or duplicate page ID: {page_id!r}")
            levels = ward_levels(raw, factors)
            new_dim = next(iter(levels.values())).shape[1]
            if dimension is not None and new_dim != dimension:
                raise ValueError("All pages must have the same embedding width")
            dimension = new_dim
            seen.add(page_id)
            name = f"{len(metadata):08d}.npy"
            metadata.append({"page_id": page_id, "source": str(info["source"]), "page": int(info["page"]), "vector_file": name})
            for f, a in levels.items():
                data = a.astype(np.float16)
                if not np.isfinite(data).all():
                    raise ValueError("Page contains values outside float16 range")
                np.save(dest / f"{f}x" / "vectors" / name, data, allow_pickle=False)
        if not metadata:
            raise ValueError("No pages to index")
        for f in factors:
            manifest = {"format": FORMAT, "factor": f, "storage_dtype": "float16", "dimension": dimension,
                        "encoder": encoder, "pages": metadata}
            (dest / f"{f}x" / "manifest.json").write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")
        os.rename(dest, root)
    return {str(f): LocalIndex(root / f"{f}x").index_bytes for f in factors}


class LocalIndex:
    """An exact disk-backed index for modest collections; no network service."""

    def __init__(self, path):
        self.path = Path(path)
        mf = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        if mf["format"] != FORMAT:
            raise ValueError("Unsupported index version")
        self.factor = mf["factor"]
        self.encoder = mf["encoder"]
        self.dimension = mf["dimension"]
        self.pages = mf["pages"]
        self.files = []
        for item in self.pages:
            if not re.fullmatch(r"\d{8}\.npy", item["vector_file"]):
                raise ValueError("Invalid vector filename")
            path = self.path / "vectors" / item["vector_file"]
            if path.is_symlink() or path.parent.is_symlink():
                raise ValueError("Index vectors must be regular local files")
            self.files.append(path)

    @property
    def index_bytes(self):
        return (self.path / "manifest.json").stat().st_size + sum(p.stat().st_size for p in self.files)

    def search_vectors(self, query_vectors, k=5):
        q = _matrix(query_vectors)
        if not 1 <= k <= 100 or q.shape[1] != self.dimension:
            raise ValueError("Require 1 <= k <= 100 and matching embedding widths")
        scores = []
        for item, path in zip(self.pages, self.files):
            page = np.load(path, allow_pickle=False)
            if page.dtype != np.dtype("float16"):
                raise ValueError("Unexpected stored vector dtype")
            scores.append({**{key: item[key] for key in ("page_id", "source", "page")}, "score": maxsim(q, page)})
        scores.sort(key=lambda item: (-item["score"], item["page_id"]))
        for rank, item in enumerate(scores[:k], 1):
            item["rank"] = rank
        return scores[:k]
