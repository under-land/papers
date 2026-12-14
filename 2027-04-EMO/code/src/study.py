from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.experiment import JsonDict, to_jsonable
from src.instance_archive import InstanceArchive


@dataclass
class Study:
    name: str | None = None
    analyzers: list[Any] = field(default_factory=list)
    instance_generators: list[Any] = field(default_factory=list)

    def prepare_instances(self, archive: InstanceArchive) -> list[JsonDict]:
        """Prepare shared inputs without executing any experiment or optimizer."""
        return [generator.prepare(archive) for generator in self.instance_generators]

    def to_json(self) -> JsonDict:
        data = {
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "name": self.name,
            "analyzers": [analyzer.to_json() for analyzer in self.analyzers],
        }
        if self.instance_generators:
            data["instance_generators"] = [generator.to_json() for generator in self.instance_generators]
        return data


def require_study(value: Any) -> Study:
    if not isinstance(value, Study):
        raise TypeError("setup() must return a Study.")
    return value
