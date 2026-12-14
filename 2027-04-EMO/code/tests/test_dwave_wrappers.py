"""Optional D-Wave tests: small synthetic QUBOs, never a study execution."""
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import subprocess
import sys
import hashlib

import numpy as np

from src.experiment import OptimizationExperiment, RunContext
from src.problems import BinaryOneMaxProblem, RandomQUBOProblem
from src.solvers.dwave_wrappers import (DWaveSimulatedAnnealingOptimizer, DWaveTabuOptimizer,
                                       TraceBackendUnavailable, qubo_model)
from src.analyzers.candidate_cooccurrence import CandidateCooccurrenceAnalyzer, cooccurrence_data
from src.storage import load_run_result, save_run_result, save_run_start
from src.repetition import repeat_run

HAS_DWAVE = find_spec("dimod") is not None and find_spec("dwave") is not None
HAS_TRACE = find_spec("alice_dwave_trace") is not None


def context(directory,seed=17,callback=None,initial=None):
    return RunContext("fixture",0,seed,Path(directory),np.random.default_rng(seed),
                      observation_callback=callback,shared_inputs={"initial_solution":initial} if initial is not None else {})


class OptionalDependencyIsolationTests(unittest.TestCase):
    def test_importing_and_discovering_optimizers_never_imports_optional_backends(self):
        program = """import builtins
original = builtins.__import__
def guarded(name,*args,**kwargs):
    if any(name == prefix or name.startswith(prefix+'.') for prefix in ('dwave','dimod','alice_dwave_trace')):
        raise ImportError('optional backend blocked')
    return original(name,*args,**kwargs)
builtins.__import__ = guarded
from src.solvers import available_solvers
assert {'dwave_tabu','dwave_simulated_annealing'} <= {s.name for s in available_solvers()}
"""
        subprocess.run([sys.executable,"-B","-c",program],check=True,capture_output=True,text=True)


@unittest.skipUnless(HAS_DWAVE,"Optional D-Wave dependencies are not installed")
class DWaveWrapperTests(unittest.TestCase):
    def test_bqm_exactly_preserves_asymmetric_matrix_diagonal_offset_and_isolates(self):
        problem = RandomQUBOProblem(dimension=5,seed=3)
        problem.qubo_matrix = np.array([[1,2,0,0,0],[-.5,-2,3,0,0],[0,-1,0,1,0],[0,0,2,0,0],[0,0,0,0,0.]])
        problem.energy_offset = 2.75
        model = qubo_model(problem)
        self.assertEqual(len(model),5)
        for bits in product((0,1),repeat=5):
            x = np.asarray(bits)
            self.assertAlmostEqual(model.energy(x),float(x@problem.qubo_matrix@x)+2.75)
        with self.assertRaises(TypeError):
            qubo_model(BinaryOneMaxProblem(dimension=5))

    def test_stock_mode_is_usable_without_loading_trace_and_reports_missing_work_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            problem = RandomQUBOProblem(dimension=7,seed=3)
            from importlib import import_module as original_import
            def import_only_stock(name):
                if name == "alice_dwave_trace":
                    raise AssertionError("stock mode must not import tracing")
                return original_import(name)
            with patch("src.solvers.dwave_wrappers.import_module",side_effect=import_only_stock):
                for optimizer in (DWaveSimulatedAnnealingOptimizer(backend="stock"),DWaveTabuOptimizer(backend="stock")):
                    result = optimizer.run(problem,context(temporary),35)
                    self.assertEqual(len(result.steps),2)
                    self.assertFalse(result.metadata["native_work_counts_available"])
                    self.assertIsNone(result.metadata["evaluation_counts"]["incremental"])
                    self.assertAlmostEqual(result.metadata["archive"][0]["objectives"][0],
                                           problem.evaluate(result.metadata["archive"][0]["solution"]))

    def test_missing_trace_fails_instead_of_silently_changing_algorithm(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch("src.solvers.dwave_wrappers.import_module",side_effect=ImportError("unavailable")):
                with self.assertRaises(TraceBackendUnavailable):
                    DWaveTabuOptimizer().run(RandomQUBOProblem(dimension=5),context(temporary),10)

    def test_single_chain_requires_explicit_population_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            problem = RandomQUBOProblem(dimension=5)
            c = context(temporary)
            c.shared_inputs = {"initial_population":[[0]*5,[1]*5]}
            with self.assertRaisesRegex(ValueError,"explicit initial_population_index"):
                DWaveTabuOptimizer(backend="stock").run(problem,c,10)
            result = DWaveTabuOptimizer(backend="stock",initial_population_index=1).run(problem,c,10)
            self.assertEqual(result.steps[0].current_solutions,[[1]*5])


@unittest.skipUnless(HAS_DWAVE and HAS_TRACE,"Build and enable the optional isolated tracing backend")
class DWaveNativeTraceTests(unittest.TestCase):
    def test_saved_singleton_traces_support_analysis_and_exact_repeat(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            problem = RandomQUBOProblem(dimension=9,seed=4)
            for optimizer in (DWaveSimulatedAnnealingOptimizer(),DWaveTabuOptimizer()):
                directory = root / optimizer.name
                directory.mkdir()
                setup = directory / "setup.py"
                setup.write_text("def setup():\n    raise AssertionError('use the saved experiment')\n")
                experiment = OptimizationExperiment(target_runs=1,problem=problem,optimizer=optimizer,
                    max_iterations=53,save_every_generations=16,save_evaluated_samples=False,
                    save_fitness_history=False,storage_mode="compact")
                run = directory / "run-fixture"
                c = context(run,initial=[0]*9)
                save_run_start(experiment,c,setup)
                result = experiment.run(c)
                save_run_result(c,result)
                self.assertEqual(load_run_result(run).to_json(),result.to_json())
                data = cooccurrence_data(problem,[run])
                self.assertEqual(data["status"],"complete")
                self.assertEqual(data["step_unit"],optimizer.step_unit)
                self.assertTrue(data["single_candidate_steps"])
                self.assertEqual(data["fitness_progression"]["source"],"recorded_current_populations")
                self.assertEqual(len(data["generations"]),len(result.steps))
                self.assertTrue(all(not frame["edges"] for frame in data["generations"]))
                CandidateCooccurrenceAnalyzer(data_format="embedded").analyze_experiment(experiment,directory)
                self.assertTrue((directory/"analysis/candidate_cooccurrence.html").is_file())
                self.assertTrue(repeat_run(run,repetitions=1,save_plots=False)["all_match"])

    def test_counters_are_exact_for_sa_and_do_not_depend_on_genome_observation(self):
        with tempfile.TemporaryDirectory() as temporary:
            problem = RandomQUBOProblem(dimension=7,seed=4)
            observed = DWaveSimulatedAnnealingOptimizer(observe_evaluated=True).run(problem,context(temporary),19)
            counted = DWaveSimulatedAnnealingOptimizer(observe_evaluated=False).run(problem,context(temporary),19)
            self.assertEqual(observed.to_json(),counted.to_json())
            counts = counted.metadata["evaluation_counts"]
            self.assertEqual((counts["full"],counts["cache_hits"],counts["reporting"]),(2,19*7,1))
            self.assertGreaterEqual(counts["incremental"],7)
            self.assertEqual(counts["incremental"] % 7,0)  # dense graph: refresh seven deltas per flip
            self.assertEqual([s.iteration for s in counted.steps],list(range(20)))

    def test_degenerate_and_one_variable_qubos_remain_faithful(self):
        with tempfile.TemporaryDirectory() as temporary:
            for dimension in (1,4):
                problem = RandomQUBOProblem(dimension=dimension,weight_std=0)
                for optimizer in (DWaveSimulatedAnnealingOptimizer(),DWaveTabuOptimizer()):
                    traced = optimizer.run(problem,context(temporary),5)
                    stock = replace(optimizer,backend="stock").run(problem,context(temporary),5)
                    self.assertEqual(traced.metadata["archive"],stock.metadata["archive"])
                    self.assertTrue(all(len(s.current_solutions[0])==dimension for s in traced.steps))

    def test_trace_matches_stock_across_parameters_and_seeds(self):
        import alice_dwave_trace as trace
        from dwave.samplers import SimulatedAnnealingSampler, TabuSampler
        problem = RandomQUBOProblem(dimension=9,seed=4)
        model = qubo_model(problem)
        configs = [(SimulatedAnnealingSampler,"SimulatedAnnealingSampler",dict(num_sweeps=19,
                    randomize_order=order,proposal_acceptance_criteria=criterion,beta_schedule_type=schedule))
                   for order in (False,True) for criterion in ("Metropolis","Gibbs") for schedule in ("linear","geometric")]
        configs += [(TabuSampler,"TabuSampler",dict(timeout=None,num_restarts=restarts,
                    lower_bound_z=150,coefficient_z_first=0,coefficient_z_restart=0)) for restarts in (0,2)]
        configs.append((SimulatedAnnealingSampler,"SimulatedAnnealingSampler",dict(num_sweeps=19,
                        beta_schedule_type="custom",beta_schedule=[.2]*7+[.8]*7+[3.]*5)))
        from src.solvers.dwave_trace import build
        fingerprint = hashlib.sha256(Path(build.__file__).read_bytes()+(build.HERE/"bridge.pyx").read_bytes()+
                                     (build.HERE/"trace_support.hpp").read_bytes()).hexdigest()
        self.assertEqual(trace.TRACE_PATCH_SHA256,fingerprint)
        for seed in (1,17,121):
            for stock_class, name, parameters in configs:
                with self.subTest(seed=seed,sampler=name,parameters=parameters):
                    inputs = dict(initial_states=(np.zeros((1,9),dtype=np.int8),list(range(9))),
                                  num_reads=1,seed=seed,initial_states_generator="none",**parameters)
                    expected = stock_class().sample(model,**inputs)
                    observed = []
                    trace.start_trace(lambda *args:observed.append(args),True)
                    try:
                        actual = getattr(trace,name)().sample(model,**inputs)
                    finally:
                        counts = trace.finish_trace()
                    np.testing.assert_array_equal(expected.record.sample,actual.record.sample)
                    np.testing.assert_allclose(expected.record.energy,actual.record.energy,rtol=0,atol=1e-12)
                    self.assertGreater(len(observed),2)
                    self.assertGreater(counts[1],0)
                    offset = model.spin.offset if name.startswith("Simulated") else model.offset
                    for _,bits,energy,_,*rest in observed:
                        self.assertAlmostEqual(float(energy+offset),problem.evaluate(bits),places=9)

    def test_wrappers_keep_one_state_and_sparse_recording_preserves_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            problem = RandomQUBOProblem(dimension=11,seed=4)
            for optimizer in (DWaveSimulatedAnnealingOptimizer(observe_evaluated=True),
                              DWaveTabuOptimizer(observe_evaluated=True)):
                seen = []
                def run(interval,history,callback):
                    experiment = OptimizationExperiment(target_runs=1,problem=problem,optimizer=optimizer,
                        max_iterations=53,save_every_generations=interval,save_evaluated_samples=False,save_fitness_history=history)
                    return experiment.run(context(temporary,callback=callback,initial=[0]*11))
                full = run(1,True,None)
                sparse = run(16,False,seen.append)
                self.assertEqual(sparse.metadata["archive"],full.metadata["archive"])
                self.assertEqual(sparse.metadata["evaluation_counts"],full.metadata["evaluation_counts"])
                indices = sorted({0,len(full.steps)-1,*range(0,len(full.steps),16)})
                self.assertEqual([s.to_json() for s in sparse.steps],[full.steps[i].to_json() for i in indices])
                self.assertTrue(all(len(s.current_solutions)==1 for s in sparse.steps))
                self.assertTrue(all(sum("kept" in c.flags for c in step.candidates)==1 for step in seen))
                self.assertNotIn("fitness_history",sparse.metadata)
                self.assertNotIn("samples",sparse.metadata)
                for kind in ("full","incremental"):
                    self.assertEqual(sum(c.evaluation_kind==kind for step in seen for c in step.candidates),
                                     sparse.metadata["evaluation_counts"][kind])
                self.assertEqual(sum("cached" in c.flags for step in seen for c in step.candidates),
                                 sparse.metadata["evaluation_counts"]["cache_hits"])
                self.assertFalse(any("cached" in c.flags and "evaluated" in c.flags
                                     for step in seen for c in step.candidates))
                stock = replace(optimizer,backend="stock").run(problem,context(temporary,initial=[0]*11),53)
                self.assertEqual(stock.metadata["archive"],sparse.metadata["archive"])

    def test_native_observer_failure_is_propagated_and_next_run_stays_usable(self):
        with tempfile.TemporaryDirectory() as temporary:
            problem = RandomQUBOProblem(dimension=7,seed=4)
            def fail(_):
                raise RuntimeError("observer failed")
            optimizer = DWaveSimulatedAnnealingOptimizer()
            with self.assertRaisesRegex(RuntimeError,"observer failed"):
                optimizer.run(problem,context(temporary,callback=fail),3)
            self.assertTrue(optimizer.run(problem,context(temporary),3).steps)


if __name__ == "__main__":
    unittest.main()
