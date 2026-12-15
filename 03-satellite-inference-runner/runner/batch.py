"""Validate a manifest and publish deterministic artifacts per completed job."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import resource
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from .adapters import Adapters, write

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
PACKAGES = ("numpy", "scipy", "rasterio", "torch", "scikit-learn", "joblib", "shapely", "pyproj")


def versions():
    return {"python": platform.python_version(), "dependencies": {
        name: importlib.metadata.version(name) for name in PACKAGES
    }}


def content(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifact_hashes(directory):
    return {path.relative_to(directory).as_posix(): content(path)
            for path in sorted(directory.rglob("*")) if path.is_file()}


def inputs_hash(paths):
    return {key: content(path) for key, path in paths.items()}


def fingerprint(job, inputs, runtime):
    logical = {"id": job["id"], "kind": job["kind"], "inputs": inputs, "runtime": runtime}
    blob = json.dumps(logical, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest(), logical


def load_manifest(path):
    return parse_manifest(json.loads(path.read_bytes()))


def parse_manifest(data):
    if (not isinstance(data, dict) or set(data) != {"schema_version", "jobs"}
            or type(data["schema_version"]) is not int or data["schema_version"] != 1):
        raise ValueError("Manifest must use schema_version 1 and contain jobs")
    jobs = data["jobs"]
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Jobs must be a nonempty list")
    seen = set()
    for row in jobs:
        if not isinstance(row, dict) or not {"id", "kind"} <= row.keys() or not isinstance(row["kind"], str):
            raise ValueError("Every job requires an ID and a workflow kind")
        name = row["id"]
        if not isinstance(name, str) or not ID.fullmatch(name) or name in seen:
            raise ValueError(f"Invalid or duplicate job ID: {name}")
        seen.add(name)
    return jobs


@contextmanager
def exclusive(root):
    with (root / ".worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another batch already owns {root}") from error
        yield


def existing(directory, key):
    record = json.loads((directory / "receipt.json").read_text())
    if record.get("fingerprint") != key or record.get("artifacts") != artifact_hashes(directory / "artifacts"):
        raise ValueError("Cached artifacts failed verification")
    return record


def run_job(job, base, root, adapters, runtime):
    paths = adapters.inputs(job, base)
    source_hashes = inputs_hash(paths)
    key, record = fingerprint(job, source_hashes, runtime)
    store = root / "cache" / key
    recovered = False
    if store.exists():
        try:
            result = existing(store, key)
        except (ValueError, OSError, AttributeError):
            quarantine = root / "quarantine"
            quarantine.mkdir(exist_ok=True)
            store.rename(quarantine / f"{key}-{uuid4().hex}")
            recovered = True
        else:
            return {"id": job["id"], "state": "cache_hit", "fingerprint": key,
                    "directory": f"cache/{key}", "artifacts": result["artifacts"]}
    with TemporaryDirectory(prefix="job-", dir=root / "staging") as scratch:
        candidate = Path(scratch) / "result"
        candidate.mkdir()
        artifacts = candidate / "artifacts"
        adapters.run(job["kind"], paths, artifacts)
        if source_hashes != inputs_hash(paths):
            raise ValueError("Input content changed during processing")
        checksums = artifact_hashes(artifacts)
        if not checksums:
            raise ValueError("The workflow produced no artifacts")
        write(candidate / "receipt.json", dict(record, fingerprint=key, artifacts=checksums))
        candidate.rename(store)
    return {"id": job["id"], "state": "processed", "fingerprint": key,
            "directory": f"cache/{key}", "artifacts": checksums, "recovered": recovered}


def atomic_report(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=".report-", delete=False) as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        scratch = Path(handle.name)
    scratch.replace(path)


def run(manifest, projects, root):
    start = perf_counter()
    manifest = Path(manifest).resolve(strict=True)
    root = Path(root).resolve()
    manifest_bytes = manifest.read_bytes()
    jobs = parse_manifest(json.loads(manifest_bytes))
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    runtime = versions()
    package = Path(__file__).parent
    runtime["runner_code"] = artifact_hashes_for_sources(package)
    adapters = Adapters(projects)
    root.mkdir(parents=True, exist_ok=True)
    outcomes = []
    with exclusive(root):
        for name in ("cache", "staging"):
            (root / name).mkdir(exist_ok=True)
        for job in jobs:
            began = perf_counter()
            try:
                result = run_job(job, manifest.parent, root, adapters, runtime)
            except (ValueError, OSError, RuntimeError, KeyError, TypeError) as error:
                result = {"id": job["id"], "state": "failed",
                          "error": f"{type(error).__name__}: {error}"}
            result["seconds"] = round(perf_counter() - began, 6)
            outcomes.append(result)
            print(json.dumps({"event": "job_result", **result}), flush=True)
        elapsed = perf_counter() - start
        processed = sum(job["state"] == "processed" for job in outcomes)
        report = {
            "schema_version": 1, "manifest_sha256": manifest_sha, "jobs": outcomes,
            "processed": processed, "cache_hits": sum(job["state"] == "cache_hit" for job in outcomes),
            "failed": sum(job["state"] == "failed" for job in outcomes),
            "wall_seconds": round(elapsed, 6), "processed_jobs_per_second": processed / elapsed,
            "peak_rss_mib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "runtime": runtime,
        }
        atomic_report(root / "report.json", report)
    return report


def artifact_hashes_for_sources(package):
    return {file.name: content(file) for file in sorted(package.glob("*.py"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--projects-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(args.manifest, args.projects_root, args.out)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"Batch error: {error}\n")
    print(f"Batch report: {args.out / 'report.json'}")
    return int(bool(report["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
