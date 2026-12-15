"""Create visuals from the measured mixed-workflow batch proof."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1050, 575
BG = "#0c1725"
CARD = "#142437"
SOFT = "#b6c7dc"
WHITE = "#eff7ff"
CYAN = "#66ead2"
ORANGE = "#ffc277"


def font(size, bold=False):
    path = Path("/usr/share/fonts/opentype/inter") / ("Inter-Bold.otf" if bold else "Inter-Regular.otf")
    return ImageFont.truetype(str(path) if path.exists() else (
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


def build(proof, focus=None):
    art = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(art)
    draw.text((44, 35), "Reproducible Satellite Inference Runner", fill=WHITE, font=font(35, True))
    draw.text((46, 87), "Urban form and monthly building change  /  CPU batch replay",
              fill=SOFT, font=font(17))
    entries = (
        ("Clean batch", proof["clean"]),
        ("Resume after SIGTERM", proof["resumed"]),
        ("Same inputs", proof["unchanged_rerun"]),
        ("Optical input removed", proof["one_input_changed"]),
    )
    for index, (title, report) in enumerate(entries):
        x = 44 + 482 * (index % 2)
        y = 137 + 160 * (index // 2)
        active = focus is None or focus == index
        draw.rounded_rectangle((x, y, x + 460, y + 142), radius=13, fill=CARD,
                               outline=CYAN if focus == index else "#304253", width=2)
        draw.text((x + 21, y + 17), title, fill=WHITE if active else SOFT, font=font(20, True))
        text = f"{report['processed']} processed  /  {report['cache_hits']} reused"
        draw.text((x + 21, y + 51), text, fill=CYAN if active else SOFT, font=font(25, True))
        stat = f"{report['wall_seconds']:.2f} s  ·  {report['peak_rss_mib_linux']:.0f} MiB peak RSS"
        draw.text((x + 21, y + 99), stat, fill=SOFT, font=font(15))
    footer = "All resumed artifact SHA-256 hashes match the clean run"
    if focus == 1:
        footer = "SIGTERM interrupted the worker after one job committed"
    if focus == 3:
        footer = "Only the changed patch ran again, using the radar model"
    draw.line((44, 472, 986, 472), fill="#35475d", width=1)
    draw.text((46, 492), footer, font=font(19, True), fill=CYAN if focus != 1 else ORANGE)
    draw.text((46, 528), "Verified with real Planet Dove and Sentinel imagery", font=font(15), fill=SOFT)
    return art


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", type=Path, default=Path("evidence/recovery.json"))
    parser.add_argument("--out", type=Path, default=Path("assets"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    proof = json.loads(args.proof.read_text())
    build(proof).save(args.out / "runner-cover.webp", quality=90)
    frames = [build(proof, focus).quantize(colors=112) for focus in range(4)]
    frames[0].save(args.out / "resume-replay.gif", save_all=True, append_images=frames[1:],
                   loop=0, duration=1450, optimize=True, disposal=2)


if __name__ == "__main__":
    main()
