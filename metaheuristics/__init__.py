"""BWKA vs ALO vs GWO: reproducible implementations and benchmark suite.

Companion code for "Comparative Analysis of the Black-winged Kite Algorithm
(BWKA) with Ant Lion Optimizer and Grey Wolf Optimizer using Benchmark
Functions for Global Optimization", 2025 AI-Driven Smart Healthcare for
Society 5.0 (IEEE). doi:10.1109/IEEECONF64992.2025.10962946
"""

from .alo import alo
from .benchmarks import BENCHMARKS, get_function
from .bwka import bwka
from .core import OptimizationResult
from .gwo import gwo
from .hybrid import bwka_pso
from .pso import pso

ALGORITHMS = {
    "BWKA": bwka,
    "GWO": gwo,
    "ALO": alo,
    "PSO": pso,
    "BWKA-PSO": bwka_pso,
}

__all__ = ["ALGORITHMS", "BENCHMARKS", "OptimizationResult", "alo", "bwka", "bwka_pso",
           "get_function", "gwo", "pso"]
__version__ = "1.0.0"
