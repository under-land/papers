"""Lightweight QUBO-only adapters with explicitly selected optional tracing."""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from importlib.metadata import version
from time import perf_counter
from typing import Any

import numpy as np

from src.experiment import RunResult, to_jsonable
from src.observations import CandidateObservation, EvaluationCounts, StepObservation
from src.recording import StepRecorder
from .base import Optimizer


class TraceBackendUnavailable(RuntimeError):
    pass


def qubo_model(problem):
    """Preserve x.T@Q@x+offset, including isolated zero-bias variables."""
    try:
        import dimod
    except ImportError as error:
        raise ImportError("Install the optional dimod and dwave-samplers packages to use these adapters.") from error
    if (not getattr(problem, "minimize", False) or getattr(problem, "objective_count", 1) != 1
            or not hasattr(problem, "qubo_matrix")):
        raise TypeError("D-Wave adapters accept scalar minimizing QUBO problems only.")
    matrix = np.asarray(problem.qubo_matrix, dtype=float)
    dimension = problem.dimension
    offset = float(getattr(problem, "energy_offset", 0.0))
    if (matrix.shape != (dimension, dimension) or dimension < 1
            or not np.isfinite(matrix).all() or not np.isfinite(offset)):
        raise ValueError("QUBOs must have a nonempty finite square matrix and finite offset.")
    model = dimod.BinaryQuadraticModel(dimension, dimod.BINARY)
    model.offset = offset
    for i in range(dimension):
        model.set_linear(i, matrix[i,i])
        for j in range(i+1,dimension):
            coefficient = matrix[i,j]+matrix[j,i]
            if coefficient:
                model.add_quadratic(i,j,coefficient)
    return model


@dataclass
class _DWaveOptimizer(Optimizer):
    backend: str = "trace"
    sampler_parameters: dict[str, Any] = field(default_factory=dict)
    initial_population_index: int | None = None
    observe_evaluated: bool = False
    record_timing: bool = False

    def _initial(self, problem, context):
        shared = context.shared_inputs
        if "initial_solution" in shared:
            initial = np.asarray(shared["initial_solution"])
        elif "initial_population" in shared:
            population = np.asarray(shared["initial_population"])
            if population.ndim != 2 or population.shape[1] != problem.dimension:
                raise ValueError("Invalid shared initial population shape.")
            index = self.initial_population_index
            if index is None:
                if len(population) != 1:
                    raise ValueError("Single-chain samplers require initial_solution or an explicit initial_population_index.")
                index = 0
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(population):
                raise ValueError("Invalid initial_population_index.")
            initial = population[index]
        else:
            initial = np.asarray(problem.sample_solution(context.rng))
        if initial.shape != (problem.dimension,) or not np.isin(initial,[0,1]).all():
            raise ValueError("Expected one complete binary initial solution.")
        return initial.astype(np.int8,copy=True)

    def _module(self):
        if self.backend == "stock":
            return import_module("dwave.samplers")
        if self.backend != "trace":
            raise ValueError("backend must be 'stock' or 'trace'.")
        try:
            module = import_module("alice_dwave_trace")
        except ImportError as error:
            raise TraceBackendUnavailable("The optional alice_dwave_trace package is unavailable. Build it separately, "
                                          "or explicitly select backend='stock' for endpoint-only sampling.") from error
        if module.TRACE_API_VERSION != 1 or module.UPSTREAM_VERSION != "1.8.0":
            raise TraceBackendUnavailable("Unsupported D-Wave tracing backend version.")
        return module

    def run(self, problem, context, max_iterations):
        if isinstance(max_iterations,bool) or not isinstance(max_iterations,int) or max_iterations < 0:
            raise ValueError("max_iterations must be a nonnegative integer.")
        model = qubo_model(problem)
        module = self._module()
        if max_iterations == 0:
            return RunResult(metadata={"optimizer":self.name,"evaluations":0,"evaluation_counts":EvaluationCounts().to_json()})
        parameters = dict(self.sampler_parameters)
        reserved = {"seed","num_reads","initial_states","initial_states_generator","interrupt_function"}
        if reserved.intersection(parameters):
            raise ValueError("Use Alice's seed and single initial solution; reserved sampler parameters: " +
                             ", ".join(sorted(reserved.intersection(parameters))))
        parameters = self._parameters(parameters,max_iterations)
        sampler = getattr(module,self.sampler_class)()
        unknown = set(parameters)-set(sampler.parameters)
        if unknown:
            raise ValueError("Unsupported sampler parameters: " + ", ".join(sorted(unknown)))
        initial = self._initial(problem,context)
        seed = int(np.random.SeedSequence([context.seed,0]).generate_state(1)[0]) % (2**31)
        recorder = StepRecorder(context,problem)
        elapsed_start = perf_counter()
        previous = EvaluationCounts()
        pending = []
        best = None
        last_kept_value = None
        offset = model.spin.offset if self.sampler_class == "SimulatedAnnealingSampler" else model.offset

        def observe(step, bits, energy, kind, full, incremental, cache_hits, reporting):
            nonlocal previous, best, last_kept_value
            value = float(energy+offset)
            if kind:
                if kind == 3:
                    pending.append(CandidateObservation(bits,[value],frozenset({"considered","cached"})))
                else:
                    pending.append(CandidateObservation(bits,[value],frozenset({"evaluated"}),
                                                        "full" if kind == 1 else "incremental"))
                return
            counts = EvaluationCounts(full,incremental,cache_hits,reporting)
            kept = CandidateObservation(bits.copy(),[value])
            last_kept_value = value
            if best is None or value < best.objectives[0]:
                best = CandidateObservation(bits.copy(),[value],frozenset({"best_so_far"}))
            increment = EvaluationCounts(counts.full-previous.full,counts.incremental-previous.incremental,
                                         counts.cache_hits-previous.cache_hits,counts.reporting-previous.reporting)
            recorder.observe(StepObservation(step,tuple(pending)+(kept,best),increment,self.step_unit))
            pending.clear()
            previous = counts

        if self.backend == "trace":
            module.start_trace(observe,self.observe_evaluated)
        else:
            # Endpoints are explicitly labelled; no invented intermediate states or work counts.
            value = float(model.energy(initial))
            recorder.observe(StepObservation(0,(CandidateObservation(initial.tolist(),[value]),),
                                             EvaluationCounts(reporting=1),"sampling_call"))
        try:
            samples = sampler.sample(model,initial_states=(initial.reshape(1,-1),list(range(problem.dimension))),
                                     initial_states_generator="none",num_reads=1,seed=seed,**parameters)
        finally:
            if self.backend == "trace":
                final_counts = module.finish_trace()
        final_bits = [int(samples.first.sample[i]) for i in range(problem.dimension)]
        final_value = float(samples.first.energy)
        if self.backend == "trace":
            # Tabu freshly scores its returned best state when constructing SampleSet.
            # Attach postprocessing work and any trailing candidate scores to a final event.
            counts = EvaluationCounts(final_counts[0],
                                      final_counts[1],final_counts[2],final_counts[3])
            if counts != previous:
                last = recorder.last.current_solutions[0]
                # Keep the last current state, not the returned incumbent archive.
                recorder.observe(StepObservation(recorder.last.iteration+1,
                    tuple(pending)+(CandidateObservation(last,[last_kept_value]),
                                    CandidateObservation(final_bits,[final_value],frozenset({"best_so_far"}))),
                    EvaluationCounts(counts.full-previous.full,counts.incremental-previous.incremental,
                                     counts.cache_hits-previous.cache_hits,counts.reporting-previous.reporting),self.step_unit))
        else:
            recorder.observe(StepObservation(1,(CandidateObservation(final_bits,[final_value]),),
                                             EvaluationCounts(),"sampling_call"))
        steps = recorder.finish()
        sampler_info = to_jsonable(samples.info)
        if not self.record_timing:
            sampler_info.pop("timing",None)
        metadata = {"optimizer":self.name,"backend":"dwave-samplers", "backend_version":(
                        module.UPSTREAM_VERSION if self.backend == "trace" else version("dwave-samplers")),
                    "instrumentation":self.backend,"parameters":to_jsonable(parameters),"seed":seed,
                    "dimod_version":version("dimod"),"numpy_version":np.__version__,
                    "single_chain":True,
                    "evaluations":recorder.evaluations.full,"archive_size":1,
                    "archive":[{"solution":final_bits,"objectives":[final_value]}],
                    "sampler_info":sampler_info,**recorder.metadata()}
        if self.record_timing:
            metadata["elapsed_seconds"] = perf_counter()-elapsed_start
        metadata["native_work_counts_available"] = self.backend == "trace"
        if self.backend == "trace":
            metadata["backend_version"] = module.UPSTREAM_VERSION
            metadata["trace_patch_sha256"] = module.TRACE_PATCH_SHA256
            metadata["trace_api_version"] = module.TRACE_API_VERSION
        if self.backend == "stock":
            metadata["evaluations"] = None
            metadata["evaluation_counts"] = {"full":None,"incremental":None,"cache_hits":None,
                                              "reporting":recorder.evaluations.reporting}
        return RunResult(steps,metadata)

    def to_json(self):
        return {**super().to_json(),"backend":self.backend,"sampler_parameters":to_jsonable(self.sampler_parameters),
                "initial_population_index":self.initial_population_index,"observe_evaluated":self.observe_evaluated,
                "record_timing":self.record_timing}


@dataclass
class DWaveSimulatedAnnealingOptimizer(_DWaveOptimizer):
    name: str = "dwave_simulated_annealing"
    sampler_class = "SimulatedAnnealingSampler"
    step_unit = "sweep"

    def _parameters(self, parameters, budget):
        if "num_sweeps" in parameters:
            raise ValueError("Set the SA sweep budget using max_iterations.")
        return {**parameters,"num_sweeps":budget}


@dataclass
class DWaveTabuOptimizer(_DWaveOptimizer):
    name: str = "dwave_tabu"
    sampler_class = "TabuSampler"
    step_unit = "tabu_event"

    def _parameters(self, parameters, budget):
        # Native Z counts considered variable updates, not accepted moves;
        # greedy-descent work can overshoot this bound, exactly as upstream.
        return {"timeout":None,"num_restarts":0,"coefficient_z_first":0,
                "coefficient_z_restart":0,"lower_bound_z":budget,**parameters}
