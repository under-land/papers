from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.experiment import OptimizationStep, RunContext, RunResult

from .base import Optimizer


@dataclass
class RandomSearchOptimizer(Optimizer):
    name: str = "random_search"

    def run(
        self,
        problem: Any,
        context: RunContext,
        max_iterations: int,
    ) -> RunResult:
        steps: list[OptimizationStep] = []

        for iteration in range(max_iterations):
            solution = problem.sample_solution(context.rng)
            problem.evaluate(solution)
            steps.append(
                OptimizationStep(
                    iteration=iteration,
                    evaluation_count=iteration + 1,
                    current_solutions=[solution],
                )
            )

        return RunResult(
            steps=steps,
            metadata={
                "optimizer": self.name,
                "evaluations": len(steps),
            },
        )
