"""Immutable, checksummed instance data shared by a study's experiments.

Only this module accesses the archive layout. Callers use logical entry keys
and payload names; neither encodes an absolute filesystem location.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from typing import Any, Mapping


class InstanceConflictError(ValueError):
    """An immutable key already identifies different data or metadata."""


class InstanceArchive:
    def __init__(self, directory: str | Path):
        self._root = Path(directory).expanduser().resolve()

    @classmethod
    def for_study(cls, study_directory: str | Path) -> InstanceArchive:
        """Open the study's archive; constructing a handle creates no files."""
        return cls(Path(study_directory) / "instances")

    def _entry(self, key: str) -> Path:
        if (not isinstance(key, str) or not key or "\\" in key
                or any(part in ("", ".", "..") for part in key.split("/"))
                or any(part.startswith(".pending-") for part in key.split("/"))
                or PurePosixPath(key).is_absolute()):
            raise ValueError("Instance keys must be relative names without '.'/'..' or reserved '.pending-' components.")
        result = self._root / key
        if not result.resolve().is_relative_to(self._root):
            raise ValueError("Instance key escapes the archive.")
        return result

    @staticmethod
    def _payload_name(name: str) -> str:
        if not isinstance(name, str) or name in ("", ".", "..", "manifest.json") or "/" in name or "\\" in name:
            raise ValueError("Payload names must be simple filenames other than manifest.json.")
        return name

    def contains(self, key: str) -> bool:
        return (self._entry(key) / "manifest.json").is_file()

    def describe(self, key: str) -> dict[str, Any]:
        entry = self._entry(key)
        record = json.loads((entry / "manifest.json").read_text())
        if record.get("schema") != "alice.instance_archive.v1" or record.get("key") != key:
            raise ValueError("Invalid instance archive record.")
        for name in record["payloads"]:
            self._payload_name(name)
        return record

    def keys(self, prefix: str | None = None) -> list[str]:
        if prefix is not None:
            self._entry(prefix)
        if not self._root.exists():
            return []
        keys = [str(path.parent.relative_to(self._root).as_posix())
                for path in self._root.rglob("manifest.json")
                if not any(part.startswith(".pending-") for part in path.relative_to(self._root).parts)]
        return sorted(key for key in keys if prefix is None or key == prefix or key.startswith(prefix + "/"))

    def get_bytes(self, key: str, name: str = "data.bin") -> bytes:
        name = self._payload_name(name)
        record = self.describe(key)
        details = record["payloads"][name]
        entry = self._entry(key)
        path = entry / name
        if path.is_symlink():
            raise ValueError("Archive payloads cannot be symbolic links.")
        data = path.read_bytes()
        if len(data) != details["bytes"] or hashlib.sha256(data).hexdigest() != details["sha256"]:
            raise ValueError("Instance payload checksum mismatch.")
        return data

    def put(self, key: str, payloads: Mapping[str, bytes], *, metadata: Any = None) -> dict[str, Any]:
        """Atomically publish an entire entry; identical writes are idempotent.

        A conflicting key is never overwritten. Concurrent creators either
        reuse identical data or receive InstanceConflictError.
        """
        destination = self._entry(key)
        if not payloads:
            raise ValueError("An instance must contain at least one payload.")
        contents = {self._payload_name(name): data for name, data in payloads.items()}
        if any(not isinstance(data, bytes) for data in contents.values()):
            raise TypeError("Payloads must be bytes; use put_json or put_array for other values.")
        metadata = json.loads(json.dumps(metadata if metadata is not None else {}, allow_nan=False))
        checksums = {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                     for name, data in sorted(contents.items())}

        def existing():
            record = self.describe(key)
            if record["metadata"] != metadata or record["payloads"] != checksums:
                raise InstanceConflictError("Instance key already contains different data or metadata: " + key)
            for name in contents:
                self.get_bytes(key, name)
            return record

        if destination.exists():
            return existing()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=destination.parent))
        try:
            for name, data in contents.items():
                (temporary / name).write_bytes(data)
            record = {"schema": "alice.instance_archive.v1", "key": key,
                      "created_at": datetime.now(timezone.utc).isoformat(),
                      "metadata": metadata, "payloads": checksums}
            (temporary / "manifest.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            try:
                os.rename(temporary, destination)
            except OSError:
                if destination.exists():
                    return existing()
                raise
            return record
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def put_bytes(self, key: str, data: bytes, *, metadata: Any = None, name: str = "data.bin"):
        return self.put(key, {name: data}, metadata=metadata)

    def put_json(self, key: str, data: Any, *, metadata: Any = None):
        encoded = (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
        return self.put_bytes(key, encoded, metadata=metadata, name="data.json")

    def get_json(self, key: str) -> Any:
        return json.loads(self.get_bytes(key, "data.json"))

    @staticmethod
    def array_bytes(data) -> bytes:
        import numpy as np
        stream = BytesIO()
        np.save(stream, np.asarray(data), allow_pickle=False)
        return stream.getvalue()

    def put_array(self, key: str, data, *, metadata: Any = None):
        return self.put_bytes(key, self.array_bytes(data), metadata=metadata, name="data.npy")

    def get_array(self, key: str, name: str = "data.npy"):
        import numpy as np
        return np.load(BytesIO(self.get_bytes(key, name)), allow_pickle=False)
