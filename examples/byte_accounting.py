"""Count every byte a local index writes, with synthetic vectors (no model, no GPU).

Half the vectors is not exactly half the bytes: each page file has a fixed .npy header,
an odd vector count rounds down, and each budget carries its own manifest.

    python examples/byte_accounting.py --pages 500 --vectors 1031
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from evidencelens.core import LocalIndex, build_indexes


def measure(pages, vectors, width=128, seed=511):
    rng = np.random.default_rng(seed)

    def rows():
        for i in range(pages):
            x = rng.standard_normal((vectors, width)).astype(np.float32)
            yield {"page_id": str(i), "source": "synthetic", "page": i + 1}, x / np.linalg.norm(x, axis=1)[:, None]

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp) / "index"
        build_indexes(root, rows(), encoder={"model": "synthetic"})
        report = {}
        for factor in (1, 2, 4):
            index = LocalIndex(root / f"{factor}x")
            payload = sum(np.load(f, mmap_mode="r").nbytes for f in index.files)
            files = sum(f.stat().st_size for f in index.files)
            manifest = (index.path / "manifest.json").stat().st_size
            report[f"{factor}x"] = {"vectors_per_page": np.load(index.files[0], mmap_mode="r").shape[0],
                                    "vector_payload_bytes": payload, "npy_header_bytes": files - payload,
                                    "manifest_bytes": manifest, "index_bytes": index.index_bytes}
        full = report["1x"]["index_bytes"]
        for row in report.values():
            row["percent_of_full"] = round(100 * row["index_bytes"] / full, 4)
            row["within_half_of_full"] = 2 * row["index_bytes"] <= full
        return {"kind": "synthetic_byte_accounting_not_benchmark", "pages": pages, "vectors_per_page": vectors,
                "width": width, "storage_dtype": "float16", "budgets": report}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pages", type=int, default=8)
    p.add_argument("--vectors", type=int, default=1031, help="vectors per page before pooling")
    a = p.parse_args()
    print(json.dumps(measure(a.pages, a.vectors), indent=2))
