from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.experiment import OptimizationStep, RunContext, RunResult

from .base import Optimizer


@dataclass
class FiniteDifferenceSGDOptimizer(Optimizer):
    name: str = "finite_difference_sgd"
    learning_rate: float = 0.01
    finite_difference_step: float = 1e-4
    gradient_batch_size: int | None = None
    noise_std: float = 0.0

    def run(
        self,
        problem: Any,
        context: RunContext,
        max_iterations: int,
    ) -> RunResult:
        if not getattr(problem, "minimize", True):
            raise ValueError("FiniteDifferenceSGDOptimizer currently supports minimization only.")

        current = np.asarray(problem.sample_solution(context.rng), dtype=float)
        lower_bound, upper_bound = bounds_for(problem, current)
        steps: list[OptimizationStep] = []
        evaluation_count = 0

        for iteration in range(max_iterations):
            gradient, used_evaluations = self.estimate_gradient(
                problem,
                current,
                context.rng,
                lower_bound,
                upper_bound,
            )
            evaluation_count += used_evaluations
            current = current - self.learning_rate * gradient
            if self.noise_std > 0.0:
                current = current + context.rng.normal(0.0, self.noise_std, size=current.shape)
            current = np.clip(current, lower_bound, upper_bound)
            problem.evaluate(current)
            evaluation_count += 1
            steps.append(
                OptimizationStep(
                    iteration=iteration,
                    evaluation_count=evaluation_count,
                    current_solutions=[current.copy()],
                )
            )

        return RunResult(
            steps=steps,
            metadata={
                "optimizer": self.name,
                "learning_rate": self.learning_rate,
                "finite_difference_step": self.finite_difference_step,
                "gradient_batch_size": self.gradient_batch_size,
                "noise_std": self.noise_std,
                "evaluations": evaluation_count,
            },
        )

    def estimate_gradient(
        self,
        problem: Any,
        current: np.ndarray,
        rng: np.random.Generator,
        lower_bound: np.ndarray,
        upper_bound: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        dimensions = np.arange(current.size)
        if self.gradient_batch_size is not None and self.gradient_batch_size < current.size:
            dimensions = rng.choice(
                dimensions,
                size=self.gradient_batch_size,
                replace=False,
            )

        gradient = np.zeros_like(current, dtype=float)
        evaluations = 0
        for dimension in dimensions:
            forward = current.copy()
            backward = current.copy()
            forward[dimension] = min(
                upper_bound[dimension],
                forward[dimension] + self.finite_difference_step,
            )
            backward[dimension] = max(
                lower_bound[dimension],
                backward[dimension] - self.finite_difference_step,
            )
            forward_value = problem.evaluate(forward)
            backward_value = problem.evaluate(backward)
            evaluations += 2
            denominator = forward[dimension] - backward[dimension]
            if denominator != 0.0:
                gradient[dimension] = (forward_value - backward_value) / denominator

        return gradient, evaluations

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        data.update(
            {
                "learning_rate": self.learning_rate,
                "finite_difference_step": self.finite_difference_step,
                "gradient_batch_size": self.gradient_batch_size,
                "noise_std": self.noise_std,
            }
        )
        return data


def bounds_for(problem: Any, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray(getattr(problem, "lower_bound", -np.inf), dtype=float)
    upper = np.asarray(getattr(problem, "upper_bound", np.inf), dtype=float)
    if lower.shape == ():
        lower = np.full_like(current, float(lower))
    if upper.shape == ():
        upper = np.full_like(current, float(upper))
    return lower, upper
