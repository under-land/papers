from pathlib import Path
import tempfile
import unittest

from src.problem_descriptions import (
    DESCRIPTION_DIRECTORY,
    PROBLEM_DESCRIPTION_CATALOG,
    description_metadata,
    markdown_to_html,
    materialize_description,
)
from src.problems import CEC2009UFProblem
from src.problems.registry import PROBLEM_CLASSES


class ProblemDescriptionTests(unittest.TestCase):
    def test_uf_description_documents_mapping_and_sources(self):
        description = description_metadata(CEC2009UFProblem(problem_id=5))

        self.assertIsNotNone(description)
        assert description is not None
        self.assertIn("x_i = lower_i + u_i", description["markdown"])
        self.assertIn("jMetalPy", description["markdown"])
        self.assertIn("Pagmo", description["markdown"])

    def test_description_is_materialized_as_analysis_artifact(self):
        description = description_metadata(CEC2009UFProblem(problem_id=9))
        assert description is not None
        with tempfile.TemporaryDirectory() as temporary_directory:
            target = materialize_description(description, Path(temporary_directory))
            self.assertEqual(target.name, "cec2009_uf.md")
            self.assertEqual(target.read_text(encoding="utf-8"), description["markdown"])

    def test_markdown_links_are_clickable(self):
        rendered = markdown_to_html("# Domain\n\nUse [jMetalPy](https://github.com/jMetal/jMetalPy).")
        self.assertIn('<a href="https://github.com/jMetal/jMetalPy"', rendered)
        self.assertIn("target=\"_blank\"", rendered)

    def test_every_registered_problem_class_has_a_description(self):
        missing = [
            problem_class.__name__ for problem_class in PROBLEM_CLASSES
            if problem_class.__name__ not in PROBLEM_DESCRIPTION_CATALOG
        ]
        self.assertEqual(missing, [])

    def test_composed_generated_and_compatibility_types_are_covered(self):
        expected = {
            "BBOBPairProblem", "BBOBBiobjProblem", "CEC2009UFProblem", "DBMOPPProblem",
            "PopulationProblem", "FactoryRobotRoute", "NonEuclideanFactoryRobotRoute",
            "OptimizationProblem",
        }
        self.assertTrue(expected.issubset(PROBLEM_DESCRIPTION_CATALOG))

    def test_every_catalog_entry_points_to_a_nonempty_markdown_artifact(self):
        for class_name, (artifact, short) in PROBLEM_DESCRIPTION_CATALOG.items():
            with self.subTest(class_name=class_name):
                self.assertTrue(short.strip())
                source = DESCRIPTION_DIRECTORY / artifact
                self.assertTrue(source.is_file())
                self.assertGreater(len(source.read_text(encoding="utf-8")), 100)


if __name__ == "__main__":
    unittest.main()
