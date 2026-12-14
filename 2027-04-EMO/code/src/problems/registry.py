from __future__ import annotations

from dataclasses import dataclass

from .base import OptimizationProblem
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
)
from .discrete import (
    BinaryOneMaxProblem,
    BinaryTwoPeaksProblem,
    NKLandscapeProblem,
    RandomQUBOProblem,
    RhoMNKLandscapeProblem,
)
from .ioh import discover_ioh_problem_names
from .navigation import NormalizedRoomWalkProblem, RoomWalkProblem
from .routing import FactoryRobotRouteProblem, NonEuclideanFactoryRobotRouteProblem


@dataclass(frozen=True)
class ProblemInfo:
    name: str
    class_path: str
    minimize: bool
    dimension: int
    objective_count: int = 1


PROBLEM_CLASSES: tuple[type[OptimizationProblem], ...] = (
    BinaryOneMaxProblem,
    BinaryTwoPeaksProblem,
    NKLandscapeProblem,
    RandomQUBOProblem,
    RhoMNKLandscapeProblem,
    BohachevskyProblem,
    GriewankProblem,
    H1Problem,
    NormalizedBohachevskyProblem,
    NormalizedGriewankProblem,
    NormalizedH1Problem,
    NormalizedRastriginProblem,
    NormalizedRoomWalkProblem,
    NormalizedSchafferProblem,
    NormalizedSchwefelProblem,
    RastriginProblem,
    RoomWalkProblem,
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
    DTLZ2Problem,
    FactoryRobotRouteProblem,
    NonEuclideanFactoryRobotRouteProblem,
)


def available_problems() -> list[ProblemInfo]:
    problems = []
    # External datasets cannot be instantiated during discovery. Zero denotes
    # a dimension that must be determined from the user's selected dataset.
    for class_name, name in (("QUBOFromInstanceArchive", "qubo_from_instance_archive"),
                             ("QUBOFromMaxCut", "qubo_from_maxcut"),
                             ("QUBOFromDataset", "qubo_from_dataset"),
                             ("QUBOFromSATQUBOLIB", "qubo_from_satqubolib")):
        problems.append(ProblemInfo(name=name, class_path=f"src.problems.{class_name}",
                                    minimize=True, dimension=0))
    for class_name, name in (("Max3SATProblem", "max3sat"), ("MaxCutProblem", "maxcut"),
                             ("MaxCutFromDataset", "maxcut_from_dataset")):
        problems.append(ProblemInfo(name=name, class_path=f"src.problems.{class_name}",
                                    minimize=False, dimension=0))
    for problem_class in PROBLEM_CLASSES:
        problem = problem_class()
        problems.append(
            ProblemInfo(
                name=problem.name,
                class_path=f"{problem_class.__module__}.{problem_class.__qualname__}",
                minimize=problem.minimize,
                dimension=problem.dimension,
                objective_count=int(getattr(problem, "objective_count", 1)),
            )
        )
    for name, problem_class_name, fid, minimize in discover_ioh_problem_names():
        problems.append(
            ProblemInfo(
                name=f"ioh_{name}",
                class_path=(
                    "src.problems.IOHProblem("
                    f"fid={fid!r}, problem_class_name={problem_class_name!r})"
                ),
                minimize=minimize,
                dimension=5,
                objective_count=1,
            )
        )

    # The UF adapter is parameterized, so list every selectable suite member
    # rather than only its UF1 dataclass default.
    for problem_id in range(1, 11):
        problems.append(
            ProblemInfo(
                name=f"cec2009_uf{problem_id}",
                class_path=(
                    "src.problems.CEC2009UFProblem("
                    f"problem_id={problem_id}, dimension=30)"
                ),
                minimize=True,
                dimension=30,
                objective_count=2 if problem_id <= 7 else 3,
            )
        )

    for function_id in range(1, 56):
        problems.append(
            ProblemInfo(
                name=f"bbob_biobj_f{function_id:02d}",
                class_path=(
                    "src.problems.BBOBBiobjProblem("
                    f"function_id={function_id}, instance_id=1, dimension=10)"
                ),
                minimize=True,
                dimension=10,
                objective_count=2,
            )
        )

    for function_id in range(56, 93):
        problems.append(
            ProblemInfo(
                name=f"bbob_biobj_ext_f{function_id:02d}",
                class_path=(
                    "src.problems.BBOBBiobjProblem("
                    f"suite_name='bbob-biobj-ext', function_id={function_id}, "
                    "instance_id=1, dimension=10)"
                ),
                minimize=True,
                dimension=10,
                objective_count=2,
            )
        )

    return sorted(problems, key=lambda item: item.name)
