"""Ephemeral optimizer observations, independent of storage and algorithm type.

Occurrences are not deduplicated: two fresh evaluations of the same vector
represent two units of work. Flags may overlap. Objective values always use the
problem's original direction, not a backend's minimization convention.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class EvaluationCounts:
    full: int = 0
    incremental: int = 0
    cache_hits: int = 0
    reporting: int = 0

    def __post_init__(self):
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 0
               for n in (self.full, self.incremental, self.cache_hits, self.reporting)):
            raise ValueError("Evaluation counts must be nonnegative integers.")

    def __add__(self, other):
        return EvaluationCounts(self.full + other.full, self.incremental + other.incremental,
                                self.cache_hits + other.cache_hits, self.reporting + other.reporting)

    def to_json(self):
        return {"full": self.full, "incremental": self.incremental,
                "cache_hits": self.cache_hits, "reporting": self.reporting}


@dataclass(frozen=True)
class CandidateObservation:
    solution: Any
    objectives: Any
    flags: frozenset[str] = field(default_factory=lambda: frozenset({"kept"}))
    evaluation_kind: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "flags", frozenset(self.flags))
        if not self.flags or any(not isinstance(flag, str) or not flag for flag in self.flags):
            raise ValueError("Candidate flags must be nonempty strings.")
        if self.evaluation_kind not in (None, "full", "incremental", "reporting"):
            raise ValueError("Unknown evaluation kind.")
        if ("evaluated" in self.flags) != (self.evaluation_kind is not None):
            raise ValueError("Evaluated occurrences must specify their evaluation kind.")
        if "evaluated" in self.flags and "cached" in self.flags:
            raise ValueError("A cached occurrence cannot be marked as freshly evaluated.")


@dataclass(frozen=True)
class StepObservation:
    iteration: int
    candidates: tuple[CandidateObservation, ...]
    evaluations: EvaluationCounts = field(default_factory=EvaluationCounts)
    unit: str = "iteration"

    def __post_init__(self):
        if isinstance(self.iteration, bool) or not isinstance(self.iteration, int) or self.iteration < 0:
            raise ValueError("Step indices must be nonnegative integers.")
        object.__setattr__(self, "candidates", tuple(self.candidates))
        for kind in ("full", "incremental", "reporting"):
            if sum(c.evaluation_kind == kind for c in self.candidates) > getattr(self.evaluations, kind):
                raise ValueError("Observed evaluation occurrences exceed the step's evaluation counts.")
        if sum("cached" in c.flags for c in self.candidates) > self.evaluations.cache_hits:
            raise ValueError("Observed cache hits exceed the step's cache count.")
        if not isinstance(self.unit, str) or not self.unit:
            raise ValueError("A step unit is required.")


ObservationCallback = Callable[[StepObservation], None]
