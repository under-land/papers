from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from exp.emo_study_adv2.common import (
    ALL_ALGORITHMS as ADV2_ALGORITHMS,
    UF_PROBLEMS as ADV2_UF_PROBLEMS,
    configured_experiment as configured_adv2_experiment,
    configured_line as configured_adv2_line,
)
from src.analyzers.obn import OBN_FLAVORS
from src.experiment import RunContext
from src.runner import ExperimentRunner, load_experiment, load_study


ADV2_DIR = Path(__file__).resolve().parents[1] / "exp" / "emo_study_adv2"


class ExperimentLineTests(unittest.TestCase):
    def test_adv2_has_80_lines_and_three_algorithms_per_line(self):
        experiment_dirs = ExperimentRunner(ADV2_DIR).discover_experiments(ADV2_DIR)
        self.assertEqual(len(experiment_dirs), 240)
        self.assertEqual(len({path.parent for path in experiment_dirs}), 80)
        for line_dir in {path.parent for path in experiment_dirs}:
            with self.subTest(line=line_dir.name):
                self.assertEqual(
                    {path.name for path in experiment_dirs if path.parent == line_dir},
                    set(ADV2_ALGORITHMS),
                )


    def test_adv2_uf_design_includes_uf5_and_uf9_at_both_dimensions(self):
        self.assertEqual(len(ADV2_UF_PROBLEMS), 20)
        self.assertTrue(
            {(5, 10), (5, 30), (9, 10), (9, 30)}.issubset(
                {(problem_id, dimension) for _, problem_id, dimension in ADV2_UF_PROBLEMS}
            )
        )
        for name, objective_count in (("uf5_d10", 2), ("uf9_d30", 3)):
            with self.subTest(problem=name):
                experiment = configured_adv2_experiment(f"{name}_moead")
                self.assertEqual(experiment.problem.objective_count, objective_count)
                self.assertEqual(configured_adv2_line(name).name, name)

    def test_adv2_study_has_current_study_analyzers(self):
        try:
            # Another study may already have loaded its own unqualified common.
            with patch.dict(sys.modules, {"common": object()}):
                study = load_study(ADV2_DIR / "setup.py")
            self.assertEqual(study.name, "emo_study_adv2")
            self.assertEqual(
                [analyzer.name for analyzer in study.analyzers],
                [
                    "fancy_fitness_scales",
                    "algorithm_graph_metric_correlations",
                    "obn_fancy_global",
                ],
            )
        finally:
            sys.modules.pop("common", None)









if __name__ == "__main__":
    unittest.main()
