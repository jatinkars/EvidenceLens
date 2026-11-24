"""Run the pinned ViDoRe benchmark with one durable shard per encoded item."""

import argparse
import fcntl
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from .benchmark import evaluate_cache
from .core import build_indexes
from .model import Encoder
from .vidore import DEFAULT_ADAPTER, RELEASES, _image_corpus, _image_rows, _load_judgments


def _atomic(path, write):
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as target:
        write(target)
        target.flush()
        os.fsync(target.fileno())
    os.replace(tmp, path)


def _json(path, value):
    _atomic(path, lambda file: file.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode()))


def _array(path, compute):
    if not path.is_file():
        a = np.asarray(compute(), dtype=np.float32)
        if a.ndim != 2 or not a.size or not np.isfinite(a).all():
            raise ValueError(f"Malformed embedding for {path.name}")
        _atomic(path, lambda file: np.save(file, a, allow_pickle=False))
        return True
    return False


def shard_ids(ids, index, count):
    """Deterministic, disjoint and complete split of numeric string IDs."""
    if not 0 <= index < count:
        raise ValueError("Require 0 <= shard index < shard count")
    return sorted(ids, key=int)[index::count]


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


class CachedEncoder:
    """Stands in for the model when every embedding must already be on disk."""

    def __init__(self, spec):
        self.spec = spec

    def image(self, _):
        raise RuntimeError("A page embedding is missing; rerun its encoding shard")

    query = image


def restrict_qrels(qrels, pool):
    clipped = {key: {pid: grade for pid, grade in grades.items() if pid in pool}
               for key, grades in qrels.items()}
    return {key: grades for key, grades in clipped.items() if any(grades.values())}


def _linear_fp32():
    """AVX512 emulation: BF16 input/weights, FP32 linear accumulation, BF16 output."""
    import torch
    from torch.nn import functional

    native = functional.linear

    def linear(input, weight, bias=None):
        if input.device.type == "cpu" and input.dtype == weight.dtype == torch.bfloat16:
            bias = None if bias is None else bias.float()
            return native(input.float(), weight.float(), bias).to(torch.bfloat16)
        return native(input, weight, bias)

    functional.linear = linear


class Split:
    def __init__(self, name, root, log_every=1):
        self.name = name
        self.dataset, self.revision, self.queries, self.qrels = _load_judgments(name)
        self.corpus, self.pool = _image_corpus(name, self.dataset, self.revision, self.qrels)
        self.root = root / name
        self.pages = self.root / "pages"
        self.query_vectors = self.root / "query-vectors"
        self.log_every = log_every
        self.seconds = {"pages": {}, "queries": {}}
        self.pages.mkdir(parents=True, exist_ok=True)
        self.query_vectors.mkdir(exist_ok=True)

    def _encode_pages(self, encoder, pool):
        missing = pool - {file.stem for file in self.pages.glob("*.npy")}
        if not missing:
            return
        for pid, img in _image_rows(self.corpus):
            if pid in missing:
                before = perf_counter()
                if _array(self.pages / f"{pid}.npy", lambda: encoder.image(img)):
                    self.seconds["pages"][pid] = perf_counter() - before
                missing.remove(pid)
                done = len(list(self.pages.glob("*.npy")))
                if done == 1 or not missing or done % self.log_every == 0:
                    print(f"{self.name}: cached page {pid} ({done}/{len(self.pool)} full corpus), "
                          f"{perf_counter() - before:.2f}s", flush=True)
                if not missing:
                    return
        raise ValueError(f"Pages not found: {sorted(missing)}")

    def _encode_queries(self, encoder, qrels):
        for idx, qid in enumerate(sorted(qrels, key=int), 1):
            before = perf_counter()
            if _array(self.query_vectors / f"{qid}.npy", lambda: encoder.query(self.queries[qid])):
                self.seconds["queries"][qid] = perf_counter() - before
                if idx == 1 or idx == len(qrels) or idx % self.log_every == 0:
                    print(f"{self.name}: cached query {qid} ({idx}/{len(qrels)})", flush=True)

    def encode_shard(self, encoder, index, count):
        self._encode_pages(encoder, set(shard_ids(self.pool, index, count)))
        self._encode_queries(encoder, {q: self.qrels[q] for q in shard_ids(self.qrels, index, count)})

    def run(self, encoder, *, preview_pages=None):
        preview = preview_pages is not None
        stage = f"preview-{preview_pages}" if preview else "full"
        out = self.root / stage
        result_file = out / "results.json"
        if result_file.exists():
            return json.loads(result_file.read_text())
        out.mkdir(exist_ok=True)
        pool = set(sorted(self.pool, key=int)[:preview_pages]) if preview else self.pool
        grades = restrict_qrels(self.qrels, pool) if preview else self.qrels
        self._encode_pages(encoder, pool)
        self._encode_queries(encoder, grades)
        indexes = out / "indexes"
        if not indexes.exists():
            rows = (({"page_id": pid, "source": self.dataset, "page": 0},
                     np.load(self.pages / f"{pid}.npy", allow_pickle=False)) for pid in sorted(pool, key=int))
            build_indexes(indexes, rows, encoder=encoder.spec)
        for qid in grades:
            p = out / f"query-{qid}.npy"
            if not p.exists():
                os.link(self.query_vectors / f"{qid}.npy", p)
        manifest_file = out / "queries.json"
        scope = ("restricted candidate pool: first numeric page IDs; judgments restricted to present pages"
                 if preview else "complete pinned ViDoRe V1 BEIR release")
        _json(manifest_file, {
            "dataset": self.dataset, "revision": self.revision, "provenance": scope, "encoder": encoder.spec,
            "queries": [{"query_id": q, "vector_file": f"query-{q}.npy", "qrels": grades[q]} for q in sorted(grades)],
        })
        result = evaluate_cache(indexes, manifest_file)
        result["scope"] = "restricted_smoke_test_not_full_benchmark" if preview else "full_dataset"
        _json(result_file, result)
        print(f"{self.name}: wrote {result_file}", flush=True)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--preview-pages", type=int, default=3)
    p.add_argument("--interim-pages", type=int)
    p.add_argument("--cpu-kernel", choices=("native", "bf16-fp32-linear"), default="native")
    p.add_argument("--preview-only", action="store_true")
    p.add_argument("--full-only", action="store_true", help="skip restricted-pool runs")
    p.add_argument("--shard", metavar="I/N", help="encode only shard I of N (0-based) and exit without scoring")
    p.add_argument("--score-only", action="store_true",
                   help="score the full splits from merged shards; never loads the model")
    p.add_argument("--device", default="cpu", help="cpu or an explicit CUDA device, e.g. cuda:0")
    p.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    a = p.parse_args()
    if not 2 <= a.preview_pages <= 25:
        p.error("--preview-pages must be in 2–25")
    if a.interim_pages is not None and not a.preview_pages < a.interim_pages <= 25:
        p.error("--interim-pages must be above --preview-pages and no more than 25")
    if a.preview_only and a.full_only:
        p.error("--preview-only and --full-only are mutually exclusive")
    shard = None
    if a.shard:
        try:
            shard = tuple(map(int, a.shard.split("/")))
            shard_ids([], *shard)
        except (TypeError, ValueError):
            p.error("--shard must look like 3/20 with 0 <= I < N")
    if a.score_only and (shard or a.preview_only):
        p.error("--score-only cannot be combined with --shard or --preview-only")
    is_cuda = a.device.startswith("cuda:")
    if a.device != "cpu" and not is_cuda:
        p.error("choose cpu or an explicit CUDA device")
    if is_cuda and a.cpu_kernel != "native":
        p.error("a CPU emulation kernel cannot be enabled for a CUDA run")
    root = Path(a.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.score_only:
            return _score_only(root)
        if a.cpu_kernel == "bf16-fp32-linear":
            _linear_fp32()
        precision = "bf16" if a.device == "cpu" and a.precision == "auto" else a.precision
        if is_cuda:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU is required for this run; no CPU fallback")
            gpu = torch.cuda.get_device_properties(a.device)
            hardware = {"device": a.device, "gpu_name": gpu.name,
                        "gpu_total_memory_bytes": gpu.total_memory, "cuda_runtime": torch.version.cuda}
            print(f"Loading pinned ColPali on {gpu.name} ({a.device})", flush=True)
        else:
            print(f"Loading pinned ColPali on CPU with {a.cpu_kernel} kernel", flush=True)
        model = Encoder(revision=DEFAULT_ADAPTER, device=a.device, precision=precision)
        if is_cuda:
            model.spec = dict(model.spec, encoding_hardware=hardware)
        else:
            model.spec = dict(model.spec, cpu_linear_kernel=a.cpu_kernel)
        splits = [Split(name, root, log_every=20 if is_cuda else 1) for name in RELEASES]
        if shard:
            started = perf_counter()
            for split in splits:
                split.encode_shard(model, *shard)
            (root / "shards").mkdir(exist_ok=True)
            _json(root / "shards" / f"{shard[0]:03d}-of-{shard[1]:03d}.json", {
                "shard": shard[0], "shard_count": shard[1], "encoder": model.spec,
                "platform": platform.platform(), "machine": platform.machine(), "cpu_model": _cpu_model(),
                "cpu_affinity_count": len(os.sched_getaffinity(0)),
                "thread_env": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                "wall_seconds_after_model_load": perf_counter() - started,
                "encoding_seconds": {s.name: s.seconds for s in splits},
            })
            return
        info = {"encoder": model.spec, "dataset_revisions": {s.name: s.revision for s in splits},
                "platform": platform.platform(), "machine": platform.machine(),
                "cpu_affinity_count": len(os.sched_getaffinity(0)), "preview_pages": a.preview_pages}
        protocol = root / "protocol.json"
        if protocol.exists() and json.loads(protocol.read_text()) != info:
            raise ValueError("Run protocol changed. Choose a new output directory.")
        _json(protocol, info)
        if not a.full_only:
            _json(root / "preview-results.json", {s.name: s.run(model, preview_pages=a.preview_pages) for s in splits})
            if a.interim_pages is not None:
                _json(root / "interim-results.json", {s.name: s.run(model, preview_pages=a.interim_pages) for s in splits})
        if not a.preview_only:
            _json(root / "full-results.json", {s.name: s.run(model) for s in splits})


def _score_only(root):
    files = sorted((root / "shards").glob("*.json"))
    shards = [json.loads(file.read_text()) for file in files]
    if not shards or sorted(s["shard"] for s in shards) != list(range(shards[0]["shard_count"])):
        raise ValueError("Shard records are missing or incomplete")
    spec = shards[0]["encoder"]
    if any(s["encoder"] != spec or s["shard_count"] != shards[0]["shard_count"] for s in shards):
        raise ValueError("Shards were encoded with different encoder settings")
    encoder = CachedEncoder(spec)
    results = {}
    for name in RELEASES:
        split = Split(name, root)
        seconds = {kind: [t for s in shards for t in s["encoding_seconds"][name][kind].values()]
                   for kind in ("pages", "queries")}
        result = split.run(encoder)
        result["encoding"] = {
            "shard_count": len(shards),
            "cpu_models": sorted({s["cpu_model"] for s in shards}),
            "cpu_affinity_counts": sorted({s["cpu_affinity_count"] for s in shards}),
            "scoring_cpu_model": _cpu_model(),
            **{f"{kind}_encoded": len(times) for kind, times in seconds.items()},
            **{f"median_seconds_per_{kind[:-1] if kind == 'pages' else 'query'}": float(np.median(times))
               for kind, times in seconds.items() if times},
        }
        results[name] = result
    _json(root / "full-results.json", results)
    print(f"wrote {root / 'full-results.json'}", flush=True)


if __name__ == "__main__":
    main()
