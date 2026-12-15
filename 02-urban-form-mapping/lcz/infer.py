"""Run one georeferenced patch and route missing sensors explicitly."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import rasterio
from rasterio.warp import transform_geom

from .features import BANDS, CLASS_CODES, CLASS_NAMES, sensor_features
from .model import matrix, probabilities


def open_patch(path, sensor):
    if path is None:
        return None, None, "missing"
    with rasterio.open(path) as raster:
        if (
            not raster.crs or raster.width != 32 or raster.height != 32
            or raster.count != BANDS[sensor]
            or raster.transform.b or raster.transform.d
            or raster.transform.a <= 0 or raster.transform.e >= 0
        ):
            raise ValueError(f"Invalid {sensor} geometry, CRS or band count: {path}")
        grid = raster.crs, raster.transform, raster.bounds
        band_data = raster.read()
        if not np.all(raster.read_masks()) or not np.isfinite(band_data).all():
            return None, grid, "incomplete_coverage"
        if sensor == "s2" and (
            not np.issubdtype(band_data.dtype, np.integer)
            or band_data.min() < 0 or band_data.max() > 10000
        ):
            raise ValueError("Sentinel-2 requires integer So2Sat reflectance scaled by 10,000")
        return sensor_features(band_data, sensor), grid, "usable"


def predict(bundle, radar, optical):
    s1, grid1, status1 = open_patch(radar, "s1")
    s2, grid2, status2 = open_patch(optical, "s2")
    if grid1 and grid2 and (grid1[0] != grid2[0] or not grid1[1].almost_equals(grid2[1], precision=1e-7)):
        raise ValueError("Sentinel-1 and Sentinel-2 patch grids do not align")
    if s1 is None and s2 is None:
        raise ValueError("No fully observed sensor patch")
    mode = "fusion" if s1 is not None and s2 is not None else ("radar" if s1 is not None else "optical")
    policy = bundle["policy"][mode]
    confidence = probabilities(bundle["models"][mode], matrix(mode, s1, s2), policy["temperature"])[0]
    rank = np.argsort(-confidence, kind="stable")
    first = int(rank[0])
    accepted = bool(confidence[first] >= policy["cutoff"])
    crs, _, (west, south, east, north) = grid1 if s1 is not None else grid2
    footprint = {
        "type": "Polygon",
        "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
    }
    attributes = {
        "mode": mode, "sentinel_1": status1, "sentinel_2": status2,
        "decision": "labelled" if accepted else "review",
        "class_code": CLASS_CODES[first] if accepted else None,
        "class_name": CLASS_NAMES[first] if accepted else None,
        "top_candidates": [{"code": CLASS_CODES[index], "name": CLASS_NAMES[index],
                            "score": round(float(confidence[index]), 8)} for index in rank[:3]],
        "acceptance_threshold": round(policy["cutoff"], 8),
    }
    scene = transform_geom(crs, "EPSG:4326", footprint, precision=9)
    return attributes, {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": scene, "properties": attributes}
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1", type=Path)
    parser.add_argument("--s2", type=Path)
    parser.add_argument("--model", type=Path, default=Path("evidence/urban-form.joblib"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result, layer = predict(joblib.load(args.model), args.s1, args.s2)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "prediction.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "patch.geojson").write_text(json.dumps(layer, indent=2) + "\n")
    print(result["mode"], result["decision"])


if __name__ == "__main__":
    main()
