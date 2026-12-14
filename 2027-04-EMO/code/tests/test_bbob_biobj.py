from __future__ import annotations

import unittest

import cocoex
import dill
import numpy as np

from src.problem_descriptions import description_metadata
from src.problems import BBOBBiobjProblem, available_problems


class BBOBBiobjTests(unittest.TestCase):
    def test_evaluation_matches_official_coco_without_transformation(self) -> None:
        problem = BBOBBiobjProblem(function_id=1, instance_id=1, dimension=10)
        suite = cocoex.Suite(
            "bbob-biobj", "instances: 1", "dimensions: 10 function_indices: 1"
        )
        upstream = suite.get_problem_by_function_dimension_instance(1, 10, 1)
        try:
            candidate = np.linspace(-4.0, 4.0, 10)
            np.testing.assert_array_equal(problem.evaluate(candidate), upstream(candidate))
            self.assertEqual(problem.objective_names, upstream.name.split("__"))
            self.assertEqual(problem.metadata["suite_problem_id"], upstream.id)
            self.assertEqual(problem.lower_bound, float(upstream.lower_bounds[0]))
            self.assertEqual(problem.upper_bound, float(upstream.upper_bounds[0]))
            self.assertNotIn("objective_upper_bounds", problem.metadata)
        finally:
            problem.close()
            upstream.free()
            suite.free()

    def test_last_function_is_available_and_instances_are_distinct(self) -> None:
        first = BBOBBiobjProblem(function_id=55, instance_id=1, dimension=10)
        second = BBOBBiobjProblem(function_id=55, instance_id=2, dimension=10)
        try:
            self.assertEqual(first.metadata["suite_problem_id"], "bbob-biobj_f55_i01_d10")
            self.assertEqual(second.metadata["suite_problem_id"], "bbob-biobj_f55_i02_d10")
            self.assertFalse(np.array_equal(first.evaluate(np.zeros(10)), second.evaluate(np.zeros(10))))
        finally:
            first.close()
            second.close()

    def test_native_handles_are_recreated_after_pickle(self) -> None:
        problem = BBOBBiobjProblem(function_id=9, instance_id=3, dimension=5)
        candidate = np.zeros(5)
        expected = problem.evaluate(candidate)
        restored = dill.loads(dill.dumps(problem))
        try:
            self.assertNotIn("_problem", restored.__dict__)
            self.assertNotIn("_suite", restored.__dict__)
            self.assertEqual(restored.to_json(), problem.to_json())
            np.testing.assert_array_equal(restored.evaluate(candidate), expected)
            restored.close()
            np.testing.assert_array_equal(restored.evaluate(candidate), expected)
        finally:
            problem.close()
            restored.close()

    def test_all_suite_functions_are_discoverable_and_documented(self) -> None:
        listed = [item for item in available_problems() if item.name.startswith("bbob_biobj_f")]
        self.assertEqual(len(listed), 55)
        self.assertEqual({item.name for item in listed}, {
            f"bbob_biobj_f{function_id:02d}" for function_id in range(1, 56)
        })
        extended = [item for item in available_problems() if item.name.startswith("bbob_biobj_ext_f")]
        self.assertEqual({item.name for item in extended}, {
            f"bbob_biobj_ext_f{function_id:02d}" for function_id in range(56, 93)
        })
        problem = BBOBBiobjProblem()
        try:
            description = description_metadata(problem)
            assert description is not None
            self.assertIn("raw COCO objective vector", description["markdown"])
            self.assertIn("coco-experiment", description["markdown"])
        finally:
            problem.close()

    def test_invalid_suite_selection_is_rejected(self) -> None:
        for kwargs in (
            {"function_id": 0}, {"function_id": 56},
            {"instance_id": 0}, {"dimension": 8}, {"suite_name": "other"},
            {"suite_name": "bbob-biobj-ext", "function_id": 93},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BBOBBiobjProblem(**kwargs)

    def test_extended_suite_exposes_function_92(self) -> None:
        problem = BBOBBiobjProblem(
            suite_name="bbob-biobj-ext", function_id=92, instance_id=1, dimension=10
        )
        try:
            self.assertEqual(problem.metadata["suite"], "bbob-biobj-ext")
            self.assertEqual(problem.metadata["suite_problem_id"], "bbob-biobj_f92_i01_d10")
            self.assertEqual(problem.evaluate(np.zeros(10)).shape, (2,))
        finally:
            problem.close()


if __name__ == "__main__":
    unittest.main()
