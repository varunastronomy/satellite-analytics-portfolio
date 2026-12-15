"""Render a real holdout cover and a six-city sensor replay."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rasterio

from lcz.features import CLASS_NAMES, radar_channels
from lcz.infer import predict

BG = "#0b1423"
PANEL = "#151f2f"
WHITE = "#eaf3ff"
SOFT = "#acbed4"
ACCENT = "#69e4ce"
GOLD = "#f4c778"
W, H = 1080, 620


def font(size, bold=False):
    selected = Path("/usr/share/fonts/opentype/inter") / ("Inter-Bold.otf" if bold else "Inter-Regular.otf")
    if selected.exists():
        return ImageFont.truetype(str(selected), size)
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def stretch(data, low=2, high=98):
    minimum, maximum = np.percentile(data, (low, high))
    return np.clip((data - minimum) / max(1e-6, maximum - minimum), 0, 1)


def chips(sample_folder, row):
    with rasterio.open(sample_folder / row["s2"]) as optical:
        rgb = optical.read([3, 2, 1]).transpose(1, 2, 0)
    with rasterio.open(sample_folder / row["s1"]) as radar:
        band = radar_channels(radar.read())[1]
    rgb = (stretch(rgb) ** 0.83 * 255).astype(np.uint8)
    sar = (stretch(band) * 255).astype(np.uint8)
    return Image.fromarray(rgb), Image.fromarray(sar).convert("RGB")


def heading(title, subtitle):
    art = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(art)
    draw.text((44, 31), title, font=font(36, True), fill=WHITE)
    draw.text((46, 82), subtitle, font=font(18), fill=SOFT)
    draw.text((46, 577), "So2Sat LCZ42 · Zhu et al. · CC BY-SA 4.0", font=font(15), fill=SOFT)
    return art, draw


def cover(args, rows, metrics):
    art, draw = heading("Urban Form Mapping", "Sentinel-1 and Sentinel-2  /  Whole-city holdout")
    for index, row in enumerate(rows):
        rgb, sar = chips(args.samples, row)
        x = 44 + index * 166
        art.paste(rgb.resize((152, 151), Image.Resampling.NEAREST), (x, 129))
        art.paste(sar.resize((152, 117), Image.Resampling.NEAREST), (x, 290))
        draw.text((x, 421), row["city"].replace("sanfrancisco", "San Francisco").title(),
                  font=font(15, True), fill=WHITE)
    columns = (46, 385, 735)
    for x, mode in zip(columns, ("radar", "optical", "fusion"), strict=True):
        value = metrics["models"][mode]["test"]
        draw.text((x, 467), f"{value['macro_f1']:.3f} macro-F1", font=font(27, True),
                  fill=ACCENT if mode == "fusion" else WHITE)
        draw.text((x, 506), f"{mode.title()}  /  {value['accuracy']:.1%} accuracy", font=font(17), fill=SOFT)
    draw.line((46, 558, 1034, 558), fill="#354459", width=1)
    draw.text((704, 577), f"{metrics['splits']['test']['samples']:,} patches · 6 unseen cities",
              font=font(15), fill=SOFT)
    return art


def frame(args, row, pair, fallback):
    title = row["city"].replace("sanfrancisco", "San Francisco").title()
    art, draw = heading("Radar, optical and missing-data fallback", f"Held-out scene  /  {title}")
    rgb, sar = chips(args.samples, row)
    for x, name, image in ((46, "Sentinel-2 RGB", rgb), (345, "Sentinel-1 VV", sar)):
        art.paste(image.resize((270, 270), Image.Resampling.NEAREST), (x, 147))
        draw.text((x, 433), name, font=font(19, True), fill=WHITE)
    draw.rounded_rectangle((644, 147, 1033, 471), 12, fill=PANEL)
    x = 666
    draw.text((x, 169), "REFERENCE", font=font(15, True), fill=SOFT)
    draw.text((x, 194), CLASS_NAMES[row["label"]], font=font(24, True), fill=WHITE)
    for y, label, result, shade in ((252, "FUSED PREDICTION", pair, ACCENT),
                                     (351, "RADAR-ONLY FALLBACK", fallback, GOLD)):
        top = result["top_candidates"][0]
        draw.text((x, y), label, font=font(14, True), fill=shade)
        draw.text((x, y + 24), top["name"], font=font(23, True), fill=WHITE)
        draw.text((x, y + 57), f"{top['score']:.1%} score · {result['decision'].title()}",
                  font=font(15), fill=SOFT)
    draw.text((46, 511), "Paired imagery  /  Real satellite chips  /  Optical omitted for the fallback",
              font=font(17), fill=SOFT)
    draw.line((46, 558, 1034, 558), fill="#354459", width=1)
    return art


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=Path("samples"))
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    parser.add_argument("--out", type=Path, default=Path("assets"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((args.samples / "index.json").read_text())
    metrics = json.loads((args.evidence / "metrics.json").read_text())
    bundle = joblib.load(args.evidence / "urban-form.joblib")
    cover(args, rows, metrics).save(args.out / "urban-form-cover.webp", quality=90)
    frames = []
    for row in rows:
        pair, _ = predict(bundle, args.samples / row["s1"], args.samples / row["s2"])
        fallback, _ = predict(bundle, args.samples / row["s1"], None)
        frames.append(frame(args, row, pair, fallback).quantize(colors=192))
    frames[0].save(args.out / "sensor-fallback-replay.gif", save_all=True, append_images=frames[1:],
                   duration=1500, loop=0, optimize=True, disposal=2)


if __name__ == "__main__":
    main()
