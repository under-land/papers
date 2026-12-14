import tempfile
import unittest
from pathlib import Path

from src.remote_lock import require_not_remotely_executing


class RemoteExecutionMarkerTests(unittest.TestCase):
    def test_unmarked_path_is_allowed(self):
        with tempfile.TemporaryDirectory() as directory:
            require_not_remotely_executing(Path(directory))

    def test_experiment_marker_blocks_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = Path(directory) / "study" / "experiment"
            experiment.mkdir(parents=True)
            (experiment / ".alice-remote.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "locked for remote execution"):
                require_not_remotely_executing(experiment)

    def test_study_marker_blocks_child_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            study = Path(directory) / "study"
            experiment = study / "experiment"
            experiment.mkdir(parents=True)
            (study / ".alice-remote.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "locked for remote execution"):
                require_not_remotely_executing(experiment)


if __name__ == "__main__":
    unittest.main()
