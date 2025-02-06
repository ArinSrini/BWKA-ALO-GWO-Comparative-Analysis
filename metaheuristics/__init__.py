"""BWKA vs ALO vs GWO: reproducible implementations and benchmark suite."""

from .alo import alo
from .benchmarks import BENCHMARKS, get_function
from .bwka import bwka
from .core import OptimizationResult
from .gwo import gwo

ALGORITHMS = {"BWKA": bwka, "GWO": gwo, "ALO": alo}

__all__ = ["ALGORITHMS", "BENCHMARKS", "OptimizationResult", "alo", "bwka", "get_function", "gwo"]
