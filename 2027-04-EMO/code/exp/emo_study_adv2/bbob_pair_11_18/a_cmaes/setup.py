import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import configured_experiment


def setup():
    experiment_dir = Path(__file__).resolve().parent
    return configured_experiment(f"{experiment_dir.parent.name}_{experiment_dir.name}")

