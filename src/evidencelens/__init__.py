"""EvidenceLens: local page retrieval with pooled multi-vector indexes and a per-query audit."""

from .core import LocalIndex, build_indexes, maxsim, ward_levels

__version__ = "0.2.0"
__all__ = ["LocalIndex", "build_indexes", "maxsim", "ward_levels"]
