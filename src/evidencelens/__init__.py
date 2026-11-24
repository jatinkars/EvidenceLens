"""EvidenceLens source distribution starter, separate from the course benchmark."""

from .core import LocalIndex, build_indexes, maxsim, ward_levels

__all__ = ["LocalIndex", "build_indexes", "maxsim", "ward_levels"]
