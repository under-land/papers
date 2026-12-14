from .base import Optimizer
from .cmaes import CMAESOptimizer
from .evolutionary import EvolutionaryOptimizer
from .gradient import FiniteDifferenceSGDOptimizer
from .multiobjective import (
    MultiObjectiveEvolutionaryOptimizer,
    ParetoRandomSearchOptimizer,
)
from .mgda import MGDAOptimizer
from .pymoo_wrappers import PymooGAOptimizer, PymooMOEADOptimizer, PymooNSGAIIOptimizer
from .pyswarms_wrappers import PySwarmsBinaryPSOOptimizer
from .random_search import RandomSearchOptimizer
from .dwave_wrappers import DWaveSimulatedAnnealingOptimizer, DWaveTabuOptimizer
from .registry import SolverInfo, available_solvers

# Explicit names for Alice-specific variants; legacy class imports remain valid.
ACMAESOptimizer = CMAESOptimizer
AMGDAOptimizer = MGDAOptimizer

__all__ = [
    "CMAESOptimizer",
    "ACMAESOptimizer",
    "EvolutionaryOptimizer",
    "FiniteDifferenceSGDOptimizer",
    "Optimizer",
    "MultiObjectiveEvolutionaryOptimizer",
    "MGDAOptimizer",
    "AMGDAOptimizer",
    "ParetoRandomSearchOptimizer",
    "RandomSearchOptimizer",
    "DWaveSimulatedAnnealingOptimizer",
    "DWaveTabuOptimizer",
    "PymooMOEADOptimizer",
    "PymooNSGAIIOptimizer",
    "PymooGAOptimizer",
    "PySwarmsBinaryPSOOptimizer",
    "SolverInfo",
    "available_solvers",
]
