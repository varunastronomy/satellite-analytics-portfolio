"""Export one deterministic paired test chip from each held-out city."""
import argparse
import json
from pathlib import Path

from lcz.prepare import tif, unpack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("samples"))
    args = parser.parse_args()
    blocks = json.loads((args.data / "blocks.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    scenes = {}
    for block in blocks:
        selection = [row for row in block["rows"] if row[1] == "test" and row[2] not in scenes]
        if not selection:
            continue
        blob = (args.data / "ranges" / block["file"]).read_bytes()
        for row in selection:
            patch_id, _, city, code, epsg, lon, lat = row[:7]
            if city in scenes:
                continue
            s1, s2 = unpack(blob, row)
            if not (tif(s1)[1] and tif(s2)[1]):
                continue
            radar, optical = f"{city}-s1.tif", f"{city}-s2.tif"
            (args.out / radar).write_bytes(s1)
            (args.out / optical).write_bytes(s2)
            scenes[city] = {"city": city, "source_id": patch_id, "label": code, "epsg": epsg,
                            "lon": lon, "lat": lat, "s1": radar, "s2": optical}
    if len(scenes) != 6:
        raise ValueError(f"Expected one usable chip from each of six test cities, got {len(scenes)}")
    with (args.out / "index.json").open("w") as stream:
        json.dump(list(dict(sorted(scenes.items())).values()), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
