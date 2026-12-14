"""Truth-table and archived population pairing checks with synthetic formulas."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.instance_archive import InstanceArchive, InstanceConflictError
from src.experiment import OptimizationExperiment, RunContext
from src.line import ArchivedInitialPopulationFactory
from src.problems import Max3SATProblem, QUBOFromInstanceArchive
from src.problems.sat_initialization import SATInitializationBatch
from src.solvers import PymooGAOptimizer


def formula_fixture(archive, labels=None):
    labels = labels or {"NuessleinNMSAT": [1,2,3,4,5], "ChancellorSAT": [5,3,1,4,2]}
    payloads = {"formula.cnf": b"p cnf 4 2\n1 -2 3 0\n-1 2 -3 0\n"}
    metadata = {}
    for transformation, order in labels.items():
        payloads[transformation+".npy"] = archive.array_bytes(np.eye(len(order)))
        metadata[transformation+".npy"] = {"variable_labels": order}
    archive.put("synthetic/formula", payloads, metadata={"payload_metadata": metadata})


class SATInitializationTests(unittest.TestCase):
    def test_ga_uses_recorded_population_and_maximizes_direct_sat(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = InstanceArchive.for_study(temporary)
            formula_fixture(archive)
            batch = SATInitializationBatch(("synthetic/formula",),123,8,1)
            batch.prepare(archive)
            problem = Max3SATProblem(archive=archive,instance_key="synthetic/formula")
            factory = ArchivedInitialPopulationFactory(problem,8,archive,batch.instance_key(0),"sat.npy")
            shared = factory(np.random.default_rng(0),0)
            experiment = OptimizationExperiment(target_runs=1,problem=problem,
                optimizer=PymooGAOptimizer(population_size=8,eliminate_duplicates=False),max_iterations=3,
                save_every_generations=2,save_evaluated_samples=False,storage_mode="compact")
            context = RunContext("fixture",0,7,Path(temporary),np.random.default_rng(7),shared_inputs=shared)
            result = experiment.run(context)
            self.assertEqual([step.iteration for step in result.steps],[0,2])
            self.assertEqual(sorted(map(tuple,result.steps[0].current_solutions)),
                             sorted(map(tuple,shared["initial_population"])))
            history = result.metadata["fitness_history"]
            self.assertEqual(history["objectives_minimize"],[False])
            for step in result.steps:
                self.assertEqual(history["steps"][step.iteration][2],
                                 [problem.evaluate(x) for x in step.current_solutions])
            self.assertGreaterEqual(max(history["steps"][-1][2]),max(history["steps"][0][2]))

    def test_direct_score_against_truth_table_and_unused_declared_variable(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = InstanceArchive.for_study(temporary)
            formula_fixture(archive)
            problem = Max3SATProblem(archive=archive,instance_key="synthetic/formula")
            self.assertEqual(problem.dimension,4)
            self.assertFalse(problem.minimize)
            self.assertIsNone(problem.best_result())
            for a,b,c,d in product((0,1),repeat=4):
                expected = int(bool(a or not b or c)) + int(bool(not a or b or not c))
                self.assertEqual(problem.evaluate([a,b,c,d]),expected)
            for invalid in ([1,0,1],[1,0,2,0],[1,0,float("nan"),0]):
                with self.assertRaises(ValueError):
                    problem.evaluate(invalid)
            with self.assertRaises(ValueError):
                Max3SATProblem(archive=archive,instance_key="synthetic/formula",dimension=3)
            self.assertNotIn(temporary,str(problem.to_json()))

    def test_all_runs_share_sat_and_auxiliary_bits_by_labels_and_replay_exactly(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = InstanceArchive.for_study(temporary)
            formula_fixture(archive)
            batch = SATInitializationBatch(("synthetic/formula",),123,7,4)
            first = batch.prepare(archive)
            self.assertEqual(first,batch.prepare(archive))
            direct = Max3SATProblem(archive=archive,instance_key="synthetic/formula")
            direct_factory = ArchivedInitialPopulationFactory(direct,7,archive,batch.instance_key(0),"sat.npy")
            arrays = {}
            for transformation in batch.transformations:
                problem = QUBOFromInstanceArchive(archive=archive,instance_key="synthetic/formula",
                                                matrix_payload=transformation+".npy")
                factory = ArchivedInitialPopulationFactory(problem,7,archive,batch.instance_key(0),transformation+".npy")
                arrays[transformation] = []
                for run in range(4):
                    sat = np.asarray(direct_factory(np.random.default_rng(1),run)["initial_population"])
                    lifted = np.asarray(factory(np.random.default_rng(2),run)["initial_population"])
                    columns = [problem.variable_labels.index(i) for i in range(1,5)]
                    np.testing.assert_array_equal(lifted[:,columns],sat)
                    arrays[transformation].append(lifted[:,np.argsort(problem.variable_labels)])
                    self.assertEqual(factory(np.random.default_rng(3),run),factory(np.random.default_rng(9),run))
                self.assertNotIn(temporary,str(factory.to_json()))
            np.testing.assert_array_equal(arrays[batch.transformations[0]],arrays[batch.transformations[1]])
            self.assertFalse(np.array_equal(arrays[batch.transformations[0]][0],arrays[batch.transformations[0]][1]))
            changed = direct_factory(np.random.default_rng(),0)
            changed["initial_population"][0][0] ^= 1
            self.assertNotEqual(changed,direct_factory(np.random.default_rng(),0))
            with self.assertRaises(IndexError):
                direct_factory(np.random.default_rng(),4)
            with self.assertRaises(InstanceConflictError):
                replace(batch,base_seed=124).prepare(archive)

    def test_missing_declared_variable_cannot_be_silently_projected(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = InstanceArchive.for_study(temporary)
            formula_fixture(archive, {"NuessleinNMSAT":[1,2,3,5],"ChancellorSAT":[1,2,3,4,5]})
            with self.assertRaisesRegex(ValueError,"every declared SAT variable"):
                SATInitializationBatch(("synthetic/formula",),123,7,4).prepare(archive)

    def test_factory_rejects_wrong_shape_or_nonbinary_recordings(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = InstanceArchive.for_study(temporary)
            formula_fixture(archive)
            problem = Max3SATProblem(archive=archive,instance_key="synthetic/formula")
            for index, data in enumerate((np.zeros((2,7,3)),np.full((2,7,4),2),np.zeros((7,4)))):
                archive.put_array(f"bad/{index}",data)
                with self.assertRaises(ValueError):
                    ArchivedInitialPopulationFactory(problem,7,archive,f"bad/{index}")


if __name__ == "__main__":
    unittest.main()
