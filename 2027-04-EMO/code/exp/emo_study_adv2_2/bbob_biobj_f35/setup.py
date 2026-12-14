from pathlib import Path

from exp.emo_study_adv2_2.common import configured_line


def setup():
    return configured_line(Path(__file__).resolve().parent.name)

