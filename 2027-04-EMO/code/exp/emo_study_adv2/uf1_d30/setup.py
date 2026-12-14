import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import configured_line


def setup():
    return configured_line(Path(__file__).resolve().parent.name)

