import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from runner.batch import exclusive, fingerprint, load_manifest, run_job


class StubAdapters:
    def __init__(self, path):
        self.path = path

    def inputs(self, job, base):
        return {"input": self.path}

    def run(self, kind, paths, output):
        output.mkdir()
        (output / "copy.txt").write_bytes(paths["input"].read_bytes())


class RunnerTests(unittest.TestCase):
    def test_reuses_only_verified_same_content(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("cache", "staging"):
                (root / name).mkdir()
            raster = root / "source.tif"
            raster.write_text("original")
            adapter = StubAdapters(raster)
            job = {"kind": "urban_form", "id": "test"}
            first = run_job(job, root, root, adapter, {})
            self.assertEqual(first["state"], "processed")
            second = run_job(job, root, root, adapter, {})
            self.assertEqual(second["state"], "cache_hit")
            bad = root / first["directory"] / "artifacts/copy.txt"
            bad.write_text("tampered")
            repaired = run_job(job, root, root, adapter, {})
            self.assertTrue(repaired["recovered"])
            self.assertEqual(first["artifacts"], repaired["artifacts"])
            self.assertEqual(len(list((root / "quarantine").iterdir())), 1)
            raster.write_text("new source")
            third = run_job(job, root, root, adapter, {})
            self.assertEqual(third["state"], "processed")
            self.assertNotEqual(third["fingerprint"], first["fingerprint"])

    def test_rejects_duplicate_and_unsafe_ids(self):
        with TemporaryDirectory() as folder:
            manifest = Path(folder) / "batch.json"
            first = {"id": "sample-1", "kind": "urban_form"}
            for jobs in ([first, first], [{"id": "../sample", "kind": "urban_form"}]):
                manifest.write_text(json.dumps({"schema_version": 1, "jobs": jobs}))
                with self.assertRaises(ValueError):
                    load_manifest(manifest)

    def test_version_and_workflow_are_part_of_cache_identity(self):
        job = {"id": "patch", "kind": "urban_form"}
        key, _ = fingerprint(job, {"weights": "abc"}, {"version": "one"})
        self.assertNotEqual(key, fingerprint(job, {"weights": "def"}, {"version": "one"})[0])
        self.assertNotEqual(key, fingerprint(job, {"weights": "abc"}, {"version": "two"})[0])

    def test_shared_cache_excludes_second_writer(self):
        with TemporaryDirectory() as folder:
            with exclusive(Path(folder)):
                with self.assertRaises(RuntimeError), exclusive(Path(folder)):
                    pass

    def test_partial_failure_does_not_publish(self):
        class BrokenAdapter(StubAdapters):
            def run(self, kind, paths, output):
                super().run(kind, paths, output)
                raise RuntimeError("stopped")

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "cache").mkdir()
            (root / "staging").mkdir()
            payload = root / "input"
            payload.write_text("part")
            job = {"id": "unit", "kind": "urban_form"}
            with self.assertRaises(RuntimeError):
                run_job(job, root, root, BrokenAdapter(payload), {})
            self.assertEqual(list((root / "cache").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
