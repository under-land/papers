from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.experiment import Experiment, JsonDict, to_jsonable


AnalyzerLevel = Literal["run", "experiment", "setup"]


@dataclass
class Analyzer:
    name: str
    level: AnalyzerLevel

    def analyze_run(self, experiment: Experiment, run_dir: Path) -> None:
        raise NotImplementedError("Run-level analyzers must implement analyze_run().")

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        raise NotImplementedError(
            "Experiment-level analyzers must implement analyze_experiment()."
        )

    def analyze_setup(self, experiment: Experiment, experiment_dir: Path) -> None:
        raise NotImplementedError("Setup-level analyzers must implement analyze_setup().")

    def to_json(self) -> JsonDict:
        return to_jsonable(
            {
                "class": f"{type(self).__module__}.{type(self).__qualname__}",
                "name": self.name,
                "level": self.level,
            }
        )
