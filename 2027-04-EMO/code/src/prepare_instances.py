"""Prepare a study's instance archive without running optimization."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .instance_archive import InstanceArchive
from .runner import load_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--archive", type=Path, help="override the study's instances directory")
    args = parser.parse_args()
    archive = InstanceArchive(args.archive) if args.archive else InstanceArchive.for_study(args.study)
    study = load_study(args.study / "setup.py")
    print(json.dumps(study.prepare_instances(archive), indent=2))


if __name__ == "__main__":
    main()
