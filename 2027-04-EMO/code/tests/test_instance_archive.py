from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.instance_archive import InstanceArchive, InstanceConflictError
from src.study import Study


class InstanceArchiveTests(unittest.TestCase):
    def test_arbitrary_bytes_json_arrays_metadata_and_idempotence(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = InstanceArchive.for_study(temporary)
            self.assertEqual(archive.keys(), [])
            self.assertFalse((Path(temporary) / "instances").exists())
            data = b"\x00\xffarbitrary instance bytes"
            first = archive.put_bytes("other_family/example", data, metadata={"seed": 17})
            self.assertEqual(first, archive.put_bytes("other_family/example", data, metadata={"seed": 17}))
            self.assertEqual(archive.get_bytes("other_family/example"), data)
            self.assertIn("+00:00", first["created_at"])
            self.assertEqual(first["metadata"], {"seed": 17})
            archive.put_json("other_family/config", {"cities": [1, 3, 2]})
            self.assertEqual(archive.get_json("other_family/config"), {"cities": [1, 3, 2]})
            matrix = np.asarray([[1, 2], [3, 4]], dtype=np.int16)
            archive.put_array("other_family/distances", matrix)
            np.testing.assert_array_equal(archive.get_array("other_family/distances"), matrix)
            self.assertEqual(len(archive.keys("other_family")), 3)
            with self.assertRaises(InstanceConflictError):
                archive.put_bytes("other_family/example", b"replacement", metadata={"seed": 17})
            self.assertEqual(archive.get_bytes("other_family/example"), data)
            archive.put("bundle/one", {"source.txt": b"source", "model.bin": b"model"})
            self.assertEqual(set(archive.describe("bundle/one")["payloads"]), {"source.txt", "model.bin"})

    def test_concurrent_creators_publish_one_complete_immutable_entry(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = InstanceArchive(temporary)
            with ThreadPoolExecutor(max_workers=8) as pool:
                records = list(pool.map(lambda _: archive.put("shared", {"a": b"a", "b": b"b"}), range(24)))
            self.assertTrue(all(record == records[0] for record in records))
            self.assertEqual(archive.keys(), ["shared"])
            self.assertEqual(archive.get_bytes("shared", "b"), b"b")
            self.assertFalse(list(Path(temporary).rglob(".pending-*")))

    def test_checksums_and_paths_are_enforced(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = InstanceArchive(temporary)
            for key in ("", "../outside", "/absolute", "a/../b", "a//b", "a/./b", "a\\b", ".pending-hidden"):
                with self.assertRaises(ValueError):
                    archive.put_bytes(key, b"payload")
            for name in ("../outside", "/absolute", "manifest.json"):
                with self.assertRaises(ValueError):
                    archive.put("example", {name: b"payload"})
            archive.put_bytes("example", b"original")
            (Path(temporary) / "example/data.bin").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                archive.get_bytes("example")
            with self.assertRaisesRegex(ValueError, "checksum"):
                archive.put_bytes("example", b"original")
            with self.assertRaises(ValueError):
                archive.put_array("objects", np.array([object()], dtype=object))

    def test_study_preparation_is_generic_and_never_runs_experiments(self):
        class CityInstanceGenerator:
            def prepare(self, archive):
                archive.put_json("routing/cities", [[0, 0], [1, 2]], metadata={"seed": 5})
                return {"key": "routing/cities"}

            def to_json(self):
                return {"generator": "synthetic_city_fixture"}

        with tempfile.TemporaryDirectory() as temporary:
            archive = InstanceArchive.for_study(temporary)
            study = Study(name="routing_fixture", instance_generators=[CityInstanceGenerator()])
            self.assertEqual(study.prepare_instances(archive), [{"key": "routing/cities"}])
            self.assertEqual(study.to_json()["instance_generators"], [{"generator": "synthetic_city_fixture"}])
            self.assertEqual(archive.get_json("routing/cities"), [[0, 0], [1, 2]])
            self.assertFalse(list(Path(temporary).rglob("run-*")))
