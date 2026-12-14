from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import configured_experiment


def setup():
    return configured_experiment("rho_mnk_k5_rho_p04_nsga2")

