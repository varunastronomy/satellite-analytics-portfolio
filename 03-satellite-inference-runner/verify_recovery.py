"""Measure clean, interrupted, resumed and single-input-change runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from runner.adapters import write
from runner.batch import load_manifest


def start(manifest, output, root):
    return [sys.executable, "-m", "runner.batch", str(manifest), "--out", str(output),
            "--projects-root", str(root)]


def execute(manifest, output, root):
    invocation = subprocess.run(start(manifest, output, root), capture_output=True, text=True, check=False)
    if invocation.returncode:
        raise RuntimeError(invocation.stdout + invocation.stderr)
    report = json.loads((output / "report.json").read_text())
    return report


def suspend(manifest, target, root):
    with subprocess.Popen(start(manifest, target, root), stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, start_new_session=True) as child:
        line = child.stdout.readline()
        if not line:
            raise RuntimeError(child.communicate()[1])
        first = json.loads(line)
        if first["event"] != "job_result" or first["state"] != "processed":
            child.terminate()
            raise RuntimeError(f"No completed task before interruption: {first}")
        child.terminate()
        child.communicate(timeout=20)
        if child.returncode >= 0:
            raise RuntimeError(f"Expected the subprocess to end by signal: {child.returncode}")
    return {"signal": -child.returncode, "last_completed_job": first["id"],
            "completed_cache_records": len(list((target / "cache").glob("*/receipt.json")))}


def artifact_map(report):
    return {job["id"]: job["artifacts"] for job in report["jobs"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("samples/batch.json"))
    parser.add_argument("--projects-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--out", type=Path, default=Path("runs/recovery-proof"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    clean = execute(args.manifest, args.out / "clean", args.projects_root)
    print(f"Clean batch: {clean['processed']} jobs in {clean['wall_seconds']:.2f}s", flush=True)
    stopped = suspend(args.manifest, args.out / "resume", args.projects_root)
    resumed = execute(args.manifest, args.out / "resume", args.projects_root)
    assert stopped["completed_cache_records"] == resumed["cache_hits"] == 1
    assert artifact_map(clean) == artifact_map(resumed)
    cached = execute(args.manifest, args.out / "resume", args.projects_root)
    assert cached["processed"] == 0 and cached["cache_hits"] == clean["processed"]
    print("SIGTERM recovery: resumed output checksums match the clean run", flush=True)
    jobs = load_manifest(args.manifest)
    for row in jobs:
        for key in row.keys() - {"id", "kind"}:
            row[key] = os.path.relpath(args.manifest.parent / row[key], args.out)
    changed_id = jobs[0]["id"]
    del jobs[0]["sentinel2"]
    changed = args.out / "changed-input.json"
    write(changed, {"schema_version": 1, "jobs": jobs})
    updated = execute(changed, args.out / "resume", args.projects_root)
    assert updated["processed"] == 1 and updated["cache_hits"] == len(jobs) - 1
    assert next(row for row in updated["jobs"] if row["state"] == "processed")["id"] == changed_id
    result = next(row for row in updated["jobs"] if row["id"] == changed_id)
    updated_prediction = json.loads(
        (args.out / "resume" / result["directory"] / "artifacts" / "prediction.json").read_text()
    )
    assert updated_prediction["mode"] == "radar" and updated_prediction["sentinel_2"] == "missing"
    unchanged = artifact_map(updated)
    stable = artifact_map(clean)
    assert all(unchanged[key] == stable[key] for key in stable if key != changed_id)
    print(f"Changed only {changed_id}: 1 processed and {updated['cache_hits']} reused", flush=True)
    result = {
        "interruption": stopped, "clean": clean, "resumed": resumed, "unchanged_rerun": cached,
        "one_input_changed": updated,
        "artifact_checksums_equal_clean_and_resumed": True,
        "changed_job_id": changed_id, "changed_job_switch": updated_prediction["mode"],
    }
    write(args.out / "verification.json", result)


if __name__ == "__main__":
    main()
