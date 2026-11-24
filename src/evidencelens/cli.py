"""CLI and local read-only MCP entry point."""

import argparse
import json
import re
from pathlib import Path

from .benchmark import evaluate_cache
from .core import FACTORS, LocalIndex, build_indexes, maxsim, ward_levels
from .model import Encoder
from .vidore import DEFAULT_ADAPTER, RELEASES, audit, pilot, prepare


def demo():
    x, a, b = [[1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]], [[0.8, 0.6], [0.8, 0.6]]
    rows = {}
    for factor in (1, 2):
        scores = {key: maxsim(x, ward_levels(value, [factor])[factor]) for key, value in (("A", a), ("B", b))}
        rows[str(factor)] = {"scores": scores, "first": max(scores, key=scores.get)}
    return {"kind": "synthetic_demo_not_benchmark", "ranks": rows}


def _live_index(path, device):
    idx = LocalIndex(path)
    # Precision and CPU kernel follow the index, so a search can never silently use a different encoder.
    encoder = Encoder(revision=idx.encoder["revision"], device=device, precision=idx.encoder.get("precision", "auto"),
                      cpu_kernel=idx.encoder.get("cpu_linear_kernel", "native"))
    if idx.encoder != encoder.spec:
        raise ValueError("Encoder settings differ from the stored index. Use matching precision/device settings.")
    return idx, encoder


def _serve(path, device):
    from mcp.server.fastmcp import FastMCP

    idx, encoder = _live_index(path, device)
    app = FastMCP("EvidenceLens")

    @app.tool()
    def search_evidence(query: str, k: int = 5) -> list[dict]:
        """Find source pages in the configured local index. Scores are not evidence of correctness."""
        if not 1 <= k <= 20 or len(query) > 2000:
            raise ValueError("Limit: 1–20 results and at most 2000 query characters")
        return idx.search_vectors(encoder.query(query), k)

    app.run(transport="stdio")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    command.add_parser("demo", help="run the offline synthetic ranking flip")
    benchmark = command.add_parser("benchmark", help="score standalone variants on one cached query manifest")
    benchmark.add_argument("--indexes", required=True, help="parent directory containing 1x, 2x and optionally 4x")
    benchmark.add_argument("--queries", required=True, help="query manifest JSON")
    benchmark.add_argument("--out", required=True, help="new results.json path")
    benchmark.add_argument("--bootstrap-samples", type=int, default=2000)
    benchmark.add_argument("--seed", type=int, default=511)
    benchmark.add_argument("--warmup", type=int, default=1)
    audit_parser = command.add_parser("vidore-audit", help="audit released query and qrel joins without weights")
    audit_parser.add_argument("dataset", choices=RELEASES)
    cache = command.add_parser("vidore-prepare", help="encode and pool a pinned ViDoRe image corpus")
    cache.add_argument("dataset", choices=RELEASES)
    cache.add_argument("--out", required=True)
    smoke = command.add_parser("vidore-pilot", help="encode one real page and query per pinned release")
    for cmd in (cache, smoke):
        cmd.add_argument("--adapter", default=DEFAULT_ADAPTER, help="full Hugging Face adapter commit hash")
        cmd.add_argument("--device", default="auto")
        cmd.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    index = command.add_parser("index", help="index trusted local PDFs")
    index.add_argument("pdf", nargs="+")
    index.add_argument("--out", required=True)
    index.add_argument("--revision", required=True, help="full Hugging Face adapter commit hash")
    index.add_argument("--factors", type=int, nargs="+", default=[2], choices=FACTORS)
    for name in ("search", "serve-mcp"):
        cmd = command.add_parser(name)
        cmd.add_argument("--index", required=True, help="one factor directory")
        cmd.add_argument("--device", default="auto")
        if name == "search":
            cmd.add_argument("query")
            cmd.add_argument("--k", type=int, default=5)
    index.add_argument("--device", default="auto")
    index.add_argument("--low-memory", action="store_true",
                       help="CPU only: BF16 weights with FP32 linear layers (about 6 GB RAM instead of 12 GB)")
    view = command.add_parser("view", help="local page comparing full and pooled rankings side by side")
    view.add_argument("--index", required=True, help="parent directory containing 1x and 2x and/or 4x")
    view.add_argument("--pdf", nargs="*", default=[], help="original PDFs, to show the ranked pages")
    view.add_argument("--device", default="auto")
    view.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.command == "demo":
        result = demo()
    elif args.command == "vidore-audit":
        result = audit(args.dataset)
    elif args.command in ("vidore-prepare", "vidore-pilot"):
        if not re.fullmatch(r"[0-9a-f]{40}", args.adapter):
            parser.error("--adapter must be a full commit SHA")
        if args.command == "vidore-prepare":
            result = prepare(args.dataset, args.out, adapter_revision=args.adapter, device=args.device,
                             precision=args.precision)
        else:
            result = pilot(adapter_revision=args.adapter, device=args.device, precision=args.precision)
    elif args.command == "benchmark":
        path = Path(args.out)
        if path.exists():
            parser.error("choose a new results path")
        result = evaluate_cache(args.indexes, args.queries, bootstrap_samples=args.bootstrap_samples,
                                seed=args.seed, warmup=args.warmup)
        with path.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")
        result = {"results": str(path), "provenance": result["provenance"], "query_count": result["query_count"],
                  "two_x_meets_point_target": result["variants"]["2"]["meets_point_target"]}
    elif args.command == "index":
        if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
            parser.error("--revision must be a full commit SHA, not a movable branch")
        if args.low_memory and args.device == "auto":
            args.device = "cpu"
        enc = Encoder(revision=args.revision, device=args.device,
                      cpu_kernel="bf16-fp32-linear" if args.low_memory else "native")
        result = {"index_bytes_by_factor": build_indexes(args.out, enc.pdf_pages(args.pdf), encoder=enc.spec, factors=args.factors)}
    elif args.command == "search":
        idx, enc = _live_index(args.index, args.device)
        result = idx.search_vectors(enc.query(args.query), args.k)
    elif args.command == "view":
        from .viewer import launch

        _, enc = _live_index(Path(args.index) / "1x", args.device)
        launch(args.index, enc, args.pdf, args.port)
        return
    else:
        _serve(args.index, args.device)
        return
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
