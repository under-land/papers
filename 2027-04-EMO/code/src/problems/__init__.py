from .base import FunctionProblem, MultiObjectiveProblem, OptimizationProblem
from .bbob_pair import BBOBPairProblem
from .bbob_biobj import BBOBBiobjProblem
from .cec2009_uf import CEC2009UFProblem
from .dbmopp import DBMOPPProblem
from .continuous import (
    BohachevskyProblem,
    DTLZ2Problem,
    GriewankProblem,
    H1Problem,
    NormalizedBohachevskyProblem,
    NormalizedGriewankProblem,
    NormalizedH1Problem,
    NormalizedRastriginProblem,
    NormalizedSchafferProblem,
    NormalizedSchwefelProblem,
    RastriginProblem,
    RosenbrockProblem,
    SchafferProblem,
    SchwefelProblem,
    SphereProblem,
    WFG1Problem,
    WFG2Problem,
    WFG3Problem,
    ZDT1Problem,
    ZDT2Problem,
    ZDT3Problem,
    sphere,
    sphere_problem,
)
from .discrete import (
    BinaryOneMaxProblem,
    BinaryTwoPeaksProblem,
    NKLandscapeProblem,
    RandomQUBOProblem,
    RhoMNKLandscapeProblem,
)
from .ioh import IOHProblem, discover_ioh_problem_names
from .navigation import NormalizedRoomWalkProblem, RoomWalkProblem
from .population import PopulationProblem
from .qubo_dataset import QUBOFromDataset, QUBOFromSATQUBOLIB
from .qubo_archive import QUBOFromInstanceArchive
from .sat import Max3SATProblem
from .maxcut import MaxCutInstance, MaxCutProblem, QUBOFromMaxCut, convert_maxcut_to_qubo
from .maxcut_dataset import MaxCutBatch, MaxCutDataset, MaxCutFromDataset
from .registry import ProblemInfo, available_problems
from .routing import (
    FactoryRobotRoute,
    FactoryRobotRouteProblem,
    NonEuclideanFactoryRobotRoute,
    NonEuclideanFactoryRobotRouteProblem,
)

__all__ = [
    "BinaryOneMaxProblem",
    "BBOBPairProblem",
    "BBOBBiobjProblem",
    "BinaryTwoPeaksProblem",
    "BohachevskyProblem",
    "CEC2009UFProblem",
    "DTLZ2Problem",
    "DBMOPPProblem",
    "FactoryRobotRouteProblem",
    "FunctionProblem",
    "GriewankProblem",
    "H1Problem",
    "IOHProblem",
    "MultiObjectiveProblem",
    "MaxCutInstance",
    "Max3SATProblem",
    "MaxCutProblem",
    "MaxCutFromDataset",
    "MaxCutDataset",
    "MaxCutBatch",
    "QUBOFromMaxCut",
    "convert_maxcut_to_qubo",
    "NKLandscapeProblem",
    "NonEuclideanFactoryRobotRouteProblem",
    "FactoryRobotRoute",
    "NonEuclideanFactoryRobotRoute",
    "NormalizedBohachevskyProblem",
    "NormalizedGriewankProblem",
    "NormalizedH1Problem",
    "NormalizedRastriginProblem",
    "NormalizedRoomWalkProblem",
    "NormalizedSchafferProblem",
    "NormalizedSchwefelProblem",
    "OptimizationProblem",
    "PopulationProblem",
    "ProblemInfo",
    "QUBOFromDataset",
    "QUBOFromInstanceArchive",
    "QUBOFromSATQUBOLIB",
    "RandomQUBOProblem",
    "RastriginProblem",
    "RoomWalkProblem",
    "RosenbrockProblem",
    "RhoMNKLandscapeProblem",
    "SchafferProblem",
    "SchwefelProblem",
    "SphereProblem",
    "WFG1Problem",
    "WFG2Problem",
    "WFG3Problem",
    "ZDT1Problem",
    "ZDT2Problem",
    "ZDT3Problem",
    "available_problems",
    "discover_ioh_problem_names",
    "sphere",
    "sphere_problem",
]
