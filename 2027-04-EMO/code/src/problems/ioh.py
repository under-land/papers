from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .base import OptimizationProblem


@dataclass
class IOHProblem(OptimizationProblem):
    name: str = "ioh"
    dimension: int = 5
    fid: int | str = 1
    instance: int = 1
    problem_class_name: str = "REAL"

    def __post_init__(self) -> None:
        problem = self.create_ioh_problem()
        self.name = f"ioh_{problem.meta_data.name}"
        self.dimension = int(problem.meta_data.n_variables)
        self.minimize = str(problem.meta_data.optimization_type).endswith("MIN")
        self.lower_bound = float(np.min(problem.bounds.lb))
        self.upper_bound = float(np.max(problem.bounds.ub))
        self.metadata.update(
            {
                "fid": self.fid,
                "instance": self.instance,
                "problem_class": self.problem_class_name,
                "ioh_name": problem.meta_data.name,
                "ioh_problem_id": problem.meta_data.problem_id,
            }
        )

    def create_ioh_problem(self) -> Any:
        import ioh

        return ioh.get_problem(
            self.fid,
            self.instance,
            self.dimension,
            getattr(ioh.ProblemClass, self.problem_class_name),
        )

    def sample_solution(self, rng: np.random.Generator) -> np.ndarray:
        problem = self.create_ioh_problem()
        lower = np.asarray(problem.bounds.lb)
        upper = np.asarray(problem.bounds.ub)
        if self.problem_class_name == "INTEGER":
            return rng.integers(lower, upper + 1, size=self.dimension)
        return rng.uniform(lower, upper, size=self.dimension)

    def evaluate(self, solution: Any) -> float:
        problem = self.create_ioh_problem()
        return float(problem(np.asarray(solution).tolist()))

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data["fid"] = self.fid
        data["instance"] = self.instance
        data["problem_class_name"] = self.problem_class_name
        return data


def discover_ioh_problem_names() -> list[tuple[str, str, int, bool]]:
    try:
        import ioh
    except ImportError:
        return []

    probe_ids = {
        "REAL": range(1, 25),
        "INTEGER": [*range(1, 26), 10001, 10002, 10003, 10004],
    }
    discovered = []
    for problem_class_name, fids in probe_ids.items():
        problem_class = getattr(ioh.ProblemClass, problem_class_name)
        for fid in fids:
            try:
                problem = ioh.get_problem(fid, 1, 5, problem_class)
            except Exception:
                continue
            minimize = str(problem.meta_data.optimization_type).endswith("MIN")
            discovered.append(
                (
                    problem.meta_data.name,
                    problem_class_name,
                    int(problem.meta_data.problem_id),
                    minimize,
                )
            )

    return sorted(discovered, key=lambda item: (item[1], item[2], item[0]))
