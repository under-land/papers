from pathlib import Path

from exp.emo_study_adv2_2.common import configured_experiment


def setup():
    directory = Path(__file__).resolve().parent
    return configured_experiment(directory.parent.name, directory.name)

