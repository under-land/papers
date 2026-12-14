from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import configured_experiment


def setup():
    return configured_experiment("bbob_pair_01_03_a_cmaes")
