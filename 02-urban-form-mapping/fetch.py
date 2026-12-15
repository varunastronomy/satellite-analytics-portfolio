"""Retrieve selected multi-sensor So2Sat patches with bounded HTTP range reads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import sleep
import urllib.request

import numpy as np
import pyarrow.parquet as pq

REPO = "isp-uv-es/so2sat-lcz42-taco"
REVISION = "81250e41a53a910a6fd4032b73b43e0fb9eccc9d"
ARCHIVE = "so2sat-lcz42.0000.zip"
CATALOG = (".tacocat/sample.parquet", ".tacocat/children.parquet", ".tacocat/COLLECTION.json")
VALIDATION_CITIES = {"munich", "mumbai", "jakarta", "tehran"}
VAL_RELEASE = ("validation", "val", "test")
BLOCK = 192
SEED = 37


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, target, bounds=None):
    if target.exists() and (bounds is None or target.stat().st_size == bounds[1] - bounds[0] + 1):
        return
    scratch = target.with_name(target.name + ".part")
    headers = {} if bounds is None else {"Range": f"bytes={bounds[0]}-{bounds[1]}"}
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as response:
                if bounds is not None and (response.status != 206 or not response.headers["Content-Range"].startswith(
                    f"bytes {bounds[0]}-{bounds[1]}/"
                )):
                    raise IOError(f"Archive did not honor requested range: {bounds}")
                data = response.read()
            if bounds is not None and len(data) != bounds[1] - bounds[0] + 1:
                raise IOError(f"Incomplete response for {bounds}")
            scratch.write_bytes(data)
            scratch.replace(target)
            return
        except (OSError, ValueError):
            if attempt == 5:
                raise
            sleep(min(10, 2 ** attempt))


def selection(folder):
    sample = pq.read_table(folder / "sample.parquet")
    splits = np.array(sample["ml:split"].to_pylist())
    source_ids = sample["internal:current_id"].to_numpy()
    rng = np.random.default_rng(SEED)
    groups = []
    for names, count in ((("train",), 128), (VAL_RELEASE, 48)):
        eligible = np.flatnonzero(np.isin(splits, names))
        windows = eligible[: len(eligible) // BLOCK * BLOCK].reshape(-1, BLOCK)
        windows = windows[np.sort(rng.choice(len(windows), count, replace=False))]
        groups.extend(source_ids[window].tolist() for window in windows)
    child = pq.read_table(folder / "children.parquet", columns=[
        "internal:parent_id", "internal:relative_path", "internal:offset", "internal:size",
    ])
    parent = child["internal:parent_id"].to_numpy()
    if not np.array_equal(parent[::2], source_ids) or not np.array_equal(parent[1::2], source_ids):
        raise ValueError("Each sample must have two adjacent sensor rasters in the catalog")
    offsets = child["internal:offset"].to_numpy().reshape(-1, 2)
    sizes = child["internal:size"].to_numpy().reshape(-1, 2)
    labels = sample["ml:class_index"].to_numpy()
    cities = sample["ml:city"].to_pylist()
    epsgs = sample["ml:epsg"].to_numpy()
    coordinates = np.stack([sample[column].to_numpy() for column in ("ml:lon", "ml:lat")], axis=1)
    sensor_first = child["internal:relative_path"][0].as_py().split("/")[-1]
    if sensor_first != "s2.tif":
        raise ValueError("Unexpected archive sensor order")
    row_of = {int(key): i for i, key in enumerate(source_ids)}
    for index, group in enumerate(groups):
        indices = [row_of[key] for key in group]
        left = int(offsets[indices].min())
        right = int((offsets[indices] + sizes[indices]).max()) - 1
        rows = []
        for key, i in zip(group, indices, strict=True):
            split = "train" if splits[i] == "train" else (
                "validation" if cities[i] in VALIDATION_CITIES else "test"
            )
            rows.append([key, split, cities[i], int(labels[i]), int(epsgs[i]),
                         *coordinates[i].tolist(), *(offsets[i] - left).tolist(), *sizes[i].tolist()])
        yield {"file": f"{index:04d}.range", "range": [left, right], "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--revision")
    args = parser.parse_args()
    data = args.data
    data.mkdir(parents=True, exist_ok=True)
    ranges = data / "ranges"
    ranges.mkdir(exist_ok=True)
    revision_file = data / "revision.txt"
    if args.revision:
        revision = args.revision
    elif revision_file.exists():
        revision = revision_file.read_text().strip()
    else:
        revision = REVISION
    if revision_file.exists() and revision_file.read_text().strip() != revision:
        raise ValueError("Use a new data directory when changing the archive revision")
    revision_file.write_text(revision + "\n")
    base = f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/"
    for name in CATALOG:
        fetch(base + name, data / name.rsplit("/", 1)[-1])
    blocks = list(selection(data))
    size = sum(block["range"][1] - block["range"][0] + 1 for block in blocks)
    if size > 2_000_000_000:
        raise ValueError(f"Selected ranges exceed the 2 GB cap: {size}")
    (data / "blocks.json").write_text(json.dumps(blocks) + "\n")
    print(f"{sum(len(b['rows']) for b in blocks):,} patches in {len(blocks)} ranges ({size / 1e6:.0f} MB)",
          flush=True)

    def get(block):
        path = ranges / block["file"]
        fetch(base + ARCHIVE, path, block["range"])
        return {"file": block["file"], "range": block["range"], "sha256": sha(path)}

    with ThreadPoolExecutor(max_workers=6) as pool:
        entries = []
        for item in pool.map(get, blocks):
            entries.append(item)
            if len(entries) % 16 == 0 or len(entries) == len(blocks):
                print(f"{len(entries)}/{len(blocks)} verified download ranges", flush=True)
    (data / "sources.json").write_text(json.dumps({
        "archive_url": base + ARCHIVE, "revision": revision, "range_bytes": size,
        "ranges": entries, "catalog": {name: sha(data / name.rsplit("/", 1)[-1]) for name in CATALOG},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
