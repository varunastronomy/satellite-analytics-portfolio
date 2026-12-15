"""Connect the two portfolio model entry points to a common artifact contract."""
import importlib
import json
from pathlib import Path
import sys

PROJECTS = {
    "urban_form": ("02-urban-form-mapping", "lcz"),
    "building_change": ("01-monthly-building-change-monitor", "monitor"),
}
REQUIRED = {
    "urban_form": {"weights"},
    "building_change": {"manifest", "weights", "policy"},
}
OPTIONAL = {
    "urban_form": {"sentinel1", "sentinel2"},
    "building_change": {"hotspot_policy"},
}


def resolved(path, base):
    if not isinstance(path, str) or not path:
        raise ValueError("Input locations must be nonempty path strings")
    return (base / path).resolve(strict=True)


class Adapters:
    def __init__(self, projects):
        self.projects = Path(projects).resolve()

    def code_inputs(self, kind):
        folder, namespace = PROJECTS[kind]
        location = self.projects / folder / namespace
        files = {f"code/{file.name}": file for file in sorted(location.glob("*.py"))}
        if not files:
            raise FileNotFoundError(f"No model package at {location}")
        return files

    def inputs(self, job, base):
        kind = job["kind"]
        if kind not in PROJECTS:
            raise ValueError(f"Unsupported workflow: {kind}")
        fields = set(job) - {"id", "kind"}
        if not REQUIRED[kind] <= fields <= REQUIRED[kind] | OPTIONAL[kind]:
            raise ValueError(f"Missing or unknown input fields for {kind}: {sorted(fields)}")
        paths = {key: resolved(job[key], base) for key in sorted(fields)}
        if kind == "urban_form" and not {"sentinel1", "sentinel2"} & fields:
            raise ValueError("Urban form inference requires at least one sensor")
        if kind == "building_change":
            origin = paths["manifest"]
            manifest = json.loads(origin.read_text())
            for stage in ("baseline", "observations"):
                for index, row in enumerate(manifest[stage]):
                    for key in ("image", "label"):
                        if key in row:
                            paths[f"source/{stage}/{index}/{key}"] = resolved(row[key], origin.parent)
        return paths | self.code_inputs(kind)

    def module(self, kind, entry):
        folder, namespace = PROJECTS[kind]
        parent = str(self.projects / folder)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        module = importlib.import_module(f"{namespace}.{entry}")
        if Path(module.__file__).resolve().parent != Path(parent).resolve() / namespace:
            raise ValueError(f"{namespace} already loaded from another project root")
        return module

    def run(self, kind, paths, out):
        if kind == "urban_form":
            import joblib

            infer = self.module(kind, "infer")
            prediction, geojson = infer.predict(joblib.load(paths["weights"]), paths.get("sentinel1"),
                                                paths.get("sentinel2"))
            out.mkdir()
            write(out / "prediction.json", prediction)
            write(out / "patch.geojson", geojson)
            return
        import torch

        torch.set_num_threads(2)
        pipeline = self.module(kind, "pipeline")
        pipeline.release(paths["manifest"], paths["weights"], paths["policy"], out,
                         paths.get("hotspot_policy"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n")
