from __future__ import annotations

from dataclasses import dataclass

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


@dataclass(frozen=True)
class SolverInfo:
    name: str
    class_path: str
    source: str


def available_solvers() -> list[SolverInfo]:
    solvers = [
        SolverInfo(name=DWaveSimulatedAnnealingOptimizer().name,
                   class_path="src.solvers.DWaveSimulatedAnnealingOptimizer",source="optional dwave-samplers 1.8.0"),
        SolverInfo(name=DWaveTabuOptimizer().name,
                   class_path="src.solvers.DWaveTabuOptimizer",source="optional dwave-samplers 1.8.0"),
        SolverInfo(name=PymooGAOptimizer().name,
                   class_path="src.solvers.PymooGAOptimizer", source="pymoo 0.6.2"),
        SolverInfo(name=PySwarmsBinaryPSOOptimizer().name,
                   class_path="src.solvers.PySwarmsBinaryPSOOptimizer", source="PySwarms 1.3.0"),
        SolverInfo(
            name=CMAESOptimizer().name,
            class_path="src.solvers.ACMAESOptimizer",
            source="Alice-specific A-CMA-ES",
        ),
        SolverInfo(
            name=RandomSearchOptimizer().name,
            class_path="src.solvers.RandomSearchOptimizer",
            source="alice",
        ),
        SolverInfo(
            name=FiniteDifferenceSGDOptimizer().name,
            class_path="src.solvers.FiniteDifferenceSGDOptimizer",
            source="alice",
        ),
        SolverInfo(
            name=EvolutionaryOptimizer().name,
            class_path="src.solvers.EvolutionaryOptimizer",
            source="alice",
        ),
        SolverInfo(
            name=ParetoRandomSearchOptimizer().name,
            class_path="src.solvers.ParetoRandomSearchOptimizer",
            source="alice",
        ),
        SolverInfo(
            name=MultiObjectiveEvolutionaryOptimizer().name,
            class_path="src.solvers.MultiObjectiveEvolutionaryOptimizer",
            source="alice",
        ),
        SolverInfo(
            name=PymooNSGAIIOptimizer().name,
            class_path="src.solvers.PymooNSGAIIOptimizer",
            source="pymoo 0.6.2",
        ),
        SolverInfo(
            name=PymooMOEADOptimizer().name,
            class_path="src.solvers.PymooMOEADOptimizer",
            source="pymoo 0.6.2",
        ),
        SolverInfo(
            name=MGDAOptimizer().name,
            class_path="src.solvers.AMGDAOptimizer",
            source="Alice-specific A-MGDA using TorchJD 0.17.0",
        ),
    ]
    return solvers
