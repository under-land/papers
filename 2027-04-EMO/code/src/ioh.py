from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .experiment import Experiment, RunContext, RunResult


def resolve_callable(
    value: Callable[..., Any] | None,
    import_path: str | None,
) -> Callable[..., Any]:
    if value is not None:
        return value
    if import_path is None:
        raise ValueError("Either a callable or an import path must be provided.")

    module_name, _, attribute = import_path.partition(":")
    if not module_name or not attribute:
        raise ValueError("Import paths must use the form 'module.submodule:callable'.")

    module = importlib.import_module(module_name)
    resolved = getattr(module, attribute)
    if not callable(resolved):
        raise TypeError(f"Resolved object is not callable: {import_path}")
    return resolved


@dataclass
class IOHBenchmarkExperiment(Experiment):
    """Run IOH's benchmark Experiment helper with a provided algorithm callable."""

    algorithm: Callable[..., Any] | None = None
    algorithm_import_path: str | None = None
    fids: list[int] = field(default_factory=lambda: [1])
    iids: list[int] = field(default_factory=lambda: [1])
    dims: list[int] = field(default_factory=lambda: [5])
    reps: int = 1
    algorithm_name: str | None = None
    logged: bool = True
    store_positions: bool = True
    ioh_kwargs: dict[str, Any] = field(default_factory=dict)

    def run(self, context: RunContext) -> RunResult:
        try:
            import ioh  # type: ignore[import-not-found]
        except ImportError as error:
            raise ImportError(
                "IOH benchmark support requires the Python 'ioh' package."
            ) from error

        algorithm = resolve_callable(self.algorithm, self.algorithm_import_path)
        output_directory = context.run_dir / "ioh"
        output_directory.mkdir(parents=True, exist_ok=True)

        def seeded_algorithm(problem: Any) -> Any:
            try:
                return algorithm(problem=problem, rng=context.rng)
            except TypeError:
                return algorithm(problem)

        ioh_kwargs = dict(self.ioh_kwargs)
        ioh_kwargs.setdefault("logger_triggers", [ioh.logger.trigger.Always()])

        experiment = ioh.Experiment(
            algorithm=seeded_algorithm,
            fids=self.fids,
            iids=self.iids,
            dims=self.dims,
            reps=self.reps,
            logged=self.logged,
            output_directory=str(output_directory),
            folder_name="ioh_data",
            algorithm_name=self.algorithm_name,
            store_positions=self.store_positions,
            zip_output=False,
            remove_data=False,
            **ioh_kwargs,
        )
        experiment()

        return RunResult(
            metadata={
                "ioh_output_directory": str(output_directory / "ioh_data"),
                "algorithm": self.algorithm_import_path or repr(algorithm),
                "seed": context.seed,
                "fids": self.fids,
                "iids": self.iids,
                "dims": self.dims,
                "reps": self.reps,
            }
        )


def wrap_problem_for_ioh(problem: Any, instance: int = 1) -> Any:
    try:
        import ioh  # type: ignore[import-not-found]
    except ImportError as error:
        raise ImportError("Problem wrapping requires the Python 'ioh' package.") from error

    optimization_type = (
        ioh.OptimizationType.MIN if problem.minimize else ioh.OptimizationType.MAX
    )
    return ioh.wrap_problem(
        problem.evaluate,
        name=problem.name,
        dimension=problem.dimension,
        instance=instance,
        optimization_type=optimization_type,
        lb=problem.lower_bound,
        ub=problem.upper_bound,
    )


def ioh_output_path(run_dir: Path) -> Path:
    return run_dir / "ioh" / "ioh_data"
