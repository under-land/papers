"""Step observation semantics and opt-in persistence, using small inputs only."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.experiment import OptimizationExperiment, RunContext
from src.observations import CandidateObservation, EvaluationCounts, StepObservation
from src.problems import BinaryOneMaxProblem
from src.recording import PopulationRecorder
from src.solvers import PymooGAOptimizer


class OptimizerObservationTests(unittest.TestCase):
    def test_flags_overlap_and_fresh_duplicate_evaluations_are_not_deduplicated(self):
        with tempfile.TemporaryDirectory() as temporary:
            seen = []
            context = RunContext("fixture",0,7,Path(temporary),np.random.default_rng(7),
                                 observation_callback=seen.append,save_every_generations=16,
                                 save_fitness_history=False)
            recorder = PopulationRecorder(context,BinaryOneMaxProblem(dimension=3))
            for i in range(35):
                candidates = (CandidateObservation([1,0,0],[1],{"evaluated","kept"},"full"),
                              CandidateObservation([1,0,0],[1],{"evaluated"},"full"),
                              CandidateObservation([1,1,1],[3],{"best_so_far"}))
                recorder.observe(StepObservation(i,candidates,EvaluationCounts(2,3,4),"move"))
            steps = recorder.finish()
            self.assertEqual(len(seen),35)
            self.assertEqual([s.iteration for s in steps],[0,16,32,34])
            self.assertTrue(all(s.current_solutions == [[1,0,0]] for s in steps))
            self.assertEqual(recorder.metadata()["evaluation_counts"],{"full":70,"incremental":105,"cache_hits":140,"reporting":0})
            self.assertNotIn("fitness_history",recorder.metadata())
            self.assertEqual(recorder.metadata()["snapshot_evaluation_counts"]["16"]["full"],34)

    def test_ga_observes_actual_evaluations_and_entire_kept_population(self):
        class CountingOneMax(BinaryOneMaxProblem):
            calls = 0
            def evaluate(self,solution):
                self.calls += 1
                return super().evaluate(solution)
        with tempfile.TemporaryDirectory() as temporary:
            problem = CountingOneMax(dimension=9)
            seen = []
            context = RunContext("fixture",0,7,Path(temporary),np.random.default_rng(7),observation_callback=seen.append)
            optimizer = PymooGAOptimizer(population_size=8,offspring_size=4,eliminate_duplicates=False)
            experiment = OptimizationExperiment(target_runs=1,problem=problem,optimizer=optimizer,max_iterations=35,
                save_every_generations=16,save_evaluated_samples=False,save_fitness_history=False)
            result = experiment.run(context)
            self.assertEqual(len(seen),35)
            self.assertEqual([sum("evaluated" in c.flags for c in step.candidates) for step in seen],[8]+[4]*34)
            self.assertTrue(all(sum("kept" in c.flags for c in step.candidates)==8 for step in seen))
            self.assertEqual(sum(step.evaluations.full for step in seen),problem.calls)
            self.assertEqual(result.metadata["evaluation_counts"]["full"],problem.calls)
            self.assertEqual([s.iteration for s in result.steps],[0,16,32,34])
            self.assertNotIn("fitness_history",result.metadata)
            self.assertNotIn("samples",result.metadata)

    def test_observation_callback_and_retention_do_not_change_ga_search(self):
        with tempfile.TemporaryDirectory() as temporary:
            problem = BinaryOneMaxProblem(dimension=9)
            optimizer = PymooGAOptimizer(population_size=8,eliminate_duplicates=False)
            def run(callback,interval,history):
                context = RunContext("fixture",0,7,Path(temporary),np.random.default_rng(7),observation_callback=callback)
                return OptimizationExperiment(target_runs=1,problem=problem,optimizer=optimizer,max_iterations=19,
                    save_every_generations=interval,save_evaluated_samples=False,save_fitness_history=history).run(context)
            full = run(None,1,True)
            seen = []
            sparse = run(seen.append,16,False)
            self.assertEqual([s.to_json() for s in sparse.steps],[full.steps[i].to_json() for i in (0,16,18)])
            self.assertEqual(full.metadata["archive"],sparse.metadata["archive"])
            self.assertEqual(full.metadata["evaluation_counts"],sparse.metadata["evaluation_counts"])

    def test_invalid_counts_and_step_sequences_fail_explicitly(self):
        for value in (-1,True,0.5):
            with self.assertRaises(ValueError):
                EvaluationCounts(full=value)
        with self.assertRaises(ValueError):
            CandidateObservation([0],[0],{"evaluated"})
        with self.assertRaises(ValueError):
            StepObservation(0,(CandidateObservation([0],[0],{"evaluated"},"full"),))
        context = RunContext("fixture",0,7,Path("."),np.random.default_rng(7))
        recorder = PopulationRecorder(context,BinaryOneMaxProblem(dimension=1))
        recorder.observe(StepObservation(0,()))
        with self.assertRaises(ValueError):
            recorder.observe(StepObservation(0,()))


if __name__ == "__main__":
    unittest.main()
