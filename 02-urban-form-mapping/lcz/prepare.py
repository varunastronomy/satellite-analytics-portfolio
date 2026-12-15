"""Decode range-cached source patches into a compact benchmark matrix."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import rasterio
from rasterio.io import MemoryFile

from .features import sensor_features


def tif(raw):
    """Return raster values, mask and a full geospatial signature."""
    with MemoryFile(raw) as file, file.open() as raster:
        if not raster.crs:
            raise ValueError("Source raster is missing a CRS")
        if raster.width != 32 or raster.height != 32:
            raise ValueError("Expected a 32×32 patch")
        return raster.read(), bool(np.all(raster.read_masks())), (
            raster.crs, raster.transform, raster.bounds,
        )


def unpack(block_bytes, row):
    _, _, _, _, _, _, _, s2_off, s1_off, s2_size, s1_size = row
    return block_bytes[s1_off:s1_off + s1_size], block_bytes[s2_off:s2_off + s2_size]


def block_features(task):
    path, rows = task
    deadline = monotonic() + 180
    while not path.exists():
        if monotonic() >= deadline:
            raise FileNotFoundError(f"Download range is unavailable: {path}")
        sleep(0.25)
    raw = path.read_bytes()
    records = []
    with rasterio.Env():
        for row in rows:
            first_tif, second_tif = unpack(raw, row)
            radar, radar_valid, r_grid = tif(first_tif)
            optical, optical_valid, o_grid = tif(second_tif)
            if not radar_valid or not optical_valid:
                continue
            if r_grid != o_grid or r_grid[0].to_epsg() != row[4]:
                raise ValueError(f"Unexpected grid for source patch {row[0]}")
            records.append((row[:7], sensor_features(radar, "s1"), sensor_features(optical, "s2")))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    blocks = json.loads((args.data / "blocks.json").read_text())
    pending = [(args.data / "ranges" / b["file"], b["rows"]) for b in blocks]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, batch in enumerate(pool.map(block_features, pending), 1):
            records.extend(batch)
            if index % 32 == 0 or index == len(blocks):
                print(f"Decoded {index}/{len(blocks)} blocks ({len(records):,} patches)", flush=True)
    metadata, radar, optical = zip(*records, strict=True)
    ids, split, city, label, epsg, lon, lat = zip(*metadata, strict=True)
    np.savez_compressed(args.data / "features.npz", id=ids, split=split, city=city, label=label,
                        epsg=epsg, lon=lon, lat=lat, radar=np.stack(radar), optical=np.stack(optical))
    print(f"Saved {len(records):,} fully observed patch pairs", flush=True)


if __name__ == "__main__":
    main()
