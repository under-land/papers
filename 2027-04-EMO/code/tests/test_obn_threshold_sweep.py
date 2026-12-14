from pathlib import Path
import hashlib
import json
import tempfile
import unittest
import numpy as np
from src.analyzers.obn import OBNGraphArtifactsAnalyzer
from src.analyzers.obn_flat import OBNFlatAnalyzer
from src.analyzers.obn_matrix import initial_thresholds, scaled_initial_thresholds
from src.experiment import OptimizationExperiment
from src.problems.base import MultiObjectiveProblem


class IdentityProblem(MultiObjectiveProblem):
    def objectives(self, solution):
        return np.asarray(solution, dtype=float)


class ThresholdSweepTests(unittest.TestCase):
    def test_exact_scaling_and_validation(self):
        base = initial_thresholds(np.array([[0., .12345], [.12345, 0.]]), [0, 1])
        scaled = scaled_initial_thresholds(base, [.25, .5, 2., 5.])
        self.assertEqual(list(scaled), ['estimate_init_x0p25', 'estimate_init_x0p5', 'estimate_init_x2', 'estimate_init_x5'])
        for item in scaled.values():
            self.assertEqual(item['value'], item['factor'] * .12345 / 2)
        for factors in [[], [0], [-1], [float('nan')], [float('inf')], [.5, .5]]:
            with self.subTest(factors=factors), self.assertRaises(ValueError):
                scaled_initial_thresholds(base, factors)

    def test_saved_matrices_additive_outputs_and_compact_views(self):
        problem = IdentityProblem(name='identity', dimension=2, lower_bound=0., upper_bound=1., objective_count=2, objectives_minimize=[True, True])
        problem.metadata.update(objective_lower_bounds=[0.,0.], objective_upper_bounds=[1.,1.])
        experiment = OptimizationExperiment(name='example', target_runs=2, problem=problem)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for i, points in enumerate([[[.1,.1],[.2,.2],[.9,.9]], [[.8,.8],[.81,.81],[.1,.1]]]):
                run = root / f'run-{i}'; run.mkdir()
                (run/'status.json').write_text(json.dumps({'status':'complete','run_id':str(i),'run_index':i}))
                (run/'trace.jsonl').write_text(''.join(json.dumps({'iteration':j,'evaluation_count':j+1,'current_solutions':[point],'current_objectives':[point]})+'\n' for j,point in enumerate(points)))
            options = dict(method_name='multi_objective_whole_population_genome/earths_mover_continuous', distance_specs=({'id':'symmetric_chamfer','distance':'symmetric_chamfer'},), flavors=('population_genome','population_objective','archive_genome','archive_objective'), merging_rule='full_matrix')
            OBNGraphArtifactsAnalyzer(**options).analyze_experiment(experiment, root)
            original={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'analysis').rglob('*') if p.is_file()}
            OBNGraphArtifactsAnalyzer(**options, threshold_multipliers=(.5,2.), require_saved_distances=True, artifact_directory='sweep_graphs', internal_artifact_directory='sweep_internal', summary_filename='sweep_graphs.json').analyze_experiment(experiment, root)
            for p,digest in original.items():
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),digest,p)
            self.assertEqual(len(list((root/'analysis/sweep_graphs').glob('*.json'))),8)
            self.assertEqual(len(list((root/'analysis/sweep_internal').glob('*.json'))),16)
            OBNFlatAnalyzer(artifact_directory='sweep_graphs',view_directory='sweep',data_filename='sweep.json',html_filename='sweep.html',include_graph_metrics=False,include_fitness_history=False,compact_json=True).analyze_experiment(experiment,root)
            for path in (root/'analysis/sweep').rglob('*.json'):
                data=json.loads(path.read_text())
                for node in data.get('nodes',[]):
                    self.assertNotIn('representative_set',node)
                    self.assertNotIn('centroid_population',node)
                    self.assertTrue(np.isfinite(node['quality']))
            matrix=next((root/'analysis/obn_distances').glob('population_genome*.npy')); matrix.unlink()
            with self.assertRaises(FileNotFoundError):
                OBNGraphArtifactsAnalyzer(**options,threshold_multipliers=(3.,),require_saved_distances=True).analyze_experiment(experiment,root)
            self.assertFalse(matrix.exists())


if __name__ == '__main__':
    unittest.main()
