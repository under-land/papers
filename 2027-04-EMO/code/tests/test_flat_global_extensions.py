from __future__ import annotations

from pathlib import Path
import unittest

from src.analysis_extension import load_extension
from src.analyzers import GlobalFlatStudyAnalyzer, OBNFlatAnalyzer, WithComputedBounds


EXP_DIR = Path(__file__).resolve().parents[1] / "exp"


class FlatGlobalExtensionTests(unittest.TestCase):
    def test_pre_study_has_analysis_only_complete_backfill_plan(self) -> None:
        for study, settings in (("emo_study_adv2", 80),):
            with self.subTest(study=study):
                plan = load_extension(EXP_DIR / study / "re_setup_flat_global.py")
                self.assertEqual(plan.name, "obn_flat_global")
                self.assertFalse(plan.setup_analyzers)
                self.assertFalse(plan.run_analyzers)
                self.assertFalse(plan.line_analyzers)
                self.assertEqual(len(plan.experiment_analyzers), 1)
                self.assertIsInstance(plan.experiment_analyzers[0], WithComputedBounds)
                self.assertIsInstance(plan.experiment_analyzers[0].analyzer, OBNFlatAnalyzer)
                self.assertEqual(len(plan.study_analyzers), 1)
                global_analyzer = plan.study_analyzers[0]
                self.assertIsInstance(global_analyzer, GlobalFlatStudyAnalyzer)
                self.assertEqual(len(global_analyzer.experiment_groups), settings)
                self.assertTrue(all(
                    set(algorithms) == {"a_cmaes", "nsga2", "moead"}
                    for algorithms in global_analyzer.experiment_groups.values()
                ))
                self.assertEqual(global_analyzer.index_filename, "obn_flat.json")


if __name__ == "__main__":
    unittest.main()
