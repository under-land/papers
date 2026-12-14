import unittest

import numpy as np

from src.problems import CEC2009UFProblem, available_problems


class CEC2009UFProblemTests(unittest.TestCase):
    def test_all_ten_problems_are_available_through_jmetalpy(self):
        from jmetal.core.solution import FloatSolution
        from jmetal.problem.multiobjective import uf

        encoded = np.linspace(0.05, 0.95, 30)
        for problem_id in range(1, 11):
            with self.subTest(problem_id=problem_id):
                problem = CEC2009UFProblem(problem_id=problem_id, dimension=30)
                expected_count = 2 if problem_id <= 7 else 3
                self.assertEqual(problem.objective_count, expected_count)
                self.assertEqual(problem.metadata["implementation"], "jMetalPy")
                self.assertEqual(problem.metadata["description_artifact"], "cec2009_uf.md")
                self.assertIn("unit-cube", problem.metadata["description_short"])

                upstream = getattr(uf, f"UF{problem_id}")(number_of_variables=30)
                solution = FloatSolution(
                    upstream.lower_bound,
                    upstream.upper_bound,
                    upstream.number_of_objectives(),
                    upstream.number_of_constraints(),
                )
                solution.variables = problem.canonical_solution(encoded).tolist()
                upstream.evaluate(solution)
                np.testing.assert_allclose(problem.evaluate(encoded), solution.objectives)

    def test_unit_cube_maps_to_canonical_bounds(self):
        problem = CEC2009UFProblem(problem_id=9, dimension=30)
        np.testing.assert_allclose(
            problem.canonical_solution(np.zeros(30)),
            problem.metadata["canonical_lower_bounds"],
        )
        np.testing.assert_allclose(
            problem.canonical_solution(np.ones(30)),
            problem.metadata["canonical_upper_bounds"],
        )

    def test_invalid_problem_and_candidate_are_rejected(self):
        with self.assertRaises(ValueError):
            CEC2009UFProblem(problem_id=11)
        problem = CEC2009UFProblem(problem_id=5)
        with self.assertRaises(ValueError):
            problem.evaluate(np.full(30, 1.1))

    def test_registry_lists_every_uf_problem(self):
        uf_problems = [
            problem for problem in available_problems()
            if problem.name.startswith("cec2009_uf")
        ]
        self.assertEqual([problem.name for problem in uf_problems], [
            "cec2009_uf1", "cec2009_uf10", "cec2009_uf2", "cec2009_uf3",
            "cec2009_uf4", "cec2009_uf5", "cec2009_uf6", "cec2009_uf7",
            "cec2009_uf8", "cec2009_uf9",
        ])


if __name__ == "__main__":
    unittest.main()
