import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from pymoo.indicators.hv import HV

from src.analyzers.obn_fitness import (
    add_fitness_popup, average_histories, fitness_bundle,
    normalized_hypervolume, run_fitness_history,
)


class FitnessHistoryTests(unittest.TestCase):
    def test_hypervolume_matches_native_for_duplicates_mixed_directions_and_outliers(self):
        rng = np.random.default_rng(3)
        lower, upper = np.array([-3., 2.]), np.array([7., 8.])
        for directions in ([True, True], [False, True], [True, False], [False, False]):
            signs = np.where(directions, 1., -1.)
            reference = np.where(directions, upper, lower) * signs
            for count in (1, 20, 100):
                values = rng.uniform([-8., -2.], [15., 13.], size=(count, 2))
                values = np.vstack([values, values[:1]])
                expected = HV(ref_point=reference)(values * signs) / np.prod(upper - lower)
                self.assertAlmostEqual(normalized_hypervolume(values, lower, upper, directions), expected, places=12)

    def test_records_current_populations_and_both_distinct_archives(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            samples = [{"solution": [i], "objectives": values} for i, values in enumerate([[8, 8], [1, 1], [9, 9], [6, 6]])]
            result = {"metadata": {"samples": samples}, "steps": [
                {"iteration": 0, "evaluation_count": 2, "current_solutions": [[0]]},
                {"iteration": 1, "evaluation_count": 4, "current_solutions": [[2]]},
            ]}
            (run / "result.json").write_text(json.dumps(result))
            (run / "status.json").write_text('{"status":"complete","seed":4,"run_index":0}')
            history = run_fitness_history(run, [0, 0], [10, 10], [True, True])
            np.testing.assert_allclose(history["population"], [.04, .01])
            np.testing.assert_allclose(history["observed_archive"], [.04, .04])
            np.testing.assert_allclose(history["evaluated_archive"], [.81, .81])
            self.assertEqual(history["evaluations"], [2, 4])
            self.assertEqual(history["seed"], 4)
            result["steps"][1]["current_solutions"] = [[99]]
            (run / "result.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "no saved objective values"):
                run_fitness_history(run, [0, 0], [10, 10], [True, True])

    def test_dense_fitness_history_works_without_evaluated_samples(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            data = {"metadata": {"fitness_history": {"objectives_minimize": [True, True],
                    "steps": [[0, 2, [[8, 8]]], [1, 4, [[6, 6]]]]}}}
            (run / "result.json").write_text(json.dumps(data))
            (run / "status.json").write_text('{"status":"complete"}')
            history = run_fitness_history(run, [0, 0], [10, 10], [True, True])
            np.testing.assert_allclose(history["population"], [.04, .16])
            self.assertEqual(history["evaluated_archive"], [None, None])

    def test_mean_uses_only_exact_recorded_checkpoints_with_equal_run_weights(self):
        a = dict(iterations=[0, 1], evaluations=[2, 4], population=[.2, .4],
                 observed_archive=[.2, .4], evaluated_archive=[None, None])
        b = dict(iterations=[0, 2], evaluations=[2, 6], population=[.6, .8],
                 observed_archive=[.6, .8], evaluated_archive=[None, None])
        means = average_histories([a, b])
        self.assertEqual([p['n'] for p in means['population']], [2, 1, 1])
        self.assertAlmostEqual(means['population'][0]['mean'], .4)
        self.assertAlmostEqual(means['population'][0]['std'], np.std([.2, .6], ddof=1))
        self.assertEqual(means['evaluated_archive'], [])
        self.assertIsNone(means['population'][1]['std'])

    def test_comparison_rejects_different_reference_boxes(self):
        a = dict(status='complete', reference_box=dict(lower_bounds=[0, 0], upper_bounds=[1, 1], objectives_minimize=[True, True]),
                 algorithm=dict(id='first', label='First', runs=[], averages={}))
        b = {**a, 'reference_box': {**a['reference_box'], 'upper_bounds': [2, 2]}}
        with self.assertRaisesRegex(ValueError, 'different reference boxes'):
            fitness_bundle([a, b], 'Example')

    def test_popup_is_idempotent_and_retains_graph_payload(self):
        original = '<body><div class="sidebar-top"><button id="comparison-button">Create figure</button></div><script>const DATA={"nodes":[{"id":"a"}]};</script></body>'
        result = add_fitness_popup(original, '../obn_fitness.html')
        again = add_fitness_popup(result, '../../obn_fitness.html')
        self.assertEqual(again.count('id="fitness-history-button"'), 1)
        self.assertEqual(again.count('id="fitness-history-dialog"'), 1)
        self.assertIn('const DATA={"nodes":[{"id":"a"}]};', again)
        self.assertIn('../../obn_fitness.html', again)

    def test_global_analyzer_combines_algorithms_but_preserves_individual_data(self):
        from src.analyzers.study_level import GlobalFlatStudyAnalyzer
        with tempfile.TemporaryDirectory() as temporary:
            study = Path(temporary)
            experiments = []
            for algorithm in ('first', 'second'):
                experiment = study / 'example' / algorithm
                analysis = experiment / 'analysis'
                analysis.mkdir(parents=True)
                (analysis / 'obn_flat.json').write_text(json.dumps({'artifacts': [
                    {'html': 'obn_flat/example.html', 'flavor': 'population_genome', 'distance': 'example'}
                ]}))
                data = dict(status='complete', reference_box=dict(lower_bounds=[0, 0], upper_bounds=[1, 1], objectives_minimize=[True, True], normalization_volume=1),
                            algorithm=dict(id=algorithm, label=algorithm, runs=[], averages={}))
                (analysis / 'obn_fitness.json').write_text(json.dumps(data))
                experiments.append(experiment)
            analyzer = GlobalFlatStudyAnalyzer(experiment_groups={'example': {'a': 'example/first', 'b': 'example/second'}},
                                              algorithm_labels={'a': 'First algorithm', 'b': 'Second algorithm'})
            analyzer.analyze_study(study, experiments)
            for experiment in experiments:
                document = (experiment / 'analysis/obn_fitness.html').read_text()
                self.assertIn('First algorithm', document)
                self.assertIn('Second algorithm', document)
                source = json.loads((experiment / 'analysis/obn_fitness.json').read_text())
                self.assertEqual(source['algorithm']['id'], experiment.name)


if __name__ == '__main__':
    unittest.main()
