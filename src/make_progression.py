"""Stitch per-epoch sample grids into a progression GIF (and a static strip).

Shows the generator visibly learning Monet's style over training.

    python -m src.make_progression --samples runs/monet/samples \
        --gif assets/progression.gif --strip assets/progression_strip.png
"""

import argparse
import glob
import os

import imageio.v2 as imageio
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", default="runs/monet/samples")
    p.add_argument("--gif", default="assets/progression.gif")
    p.add_argument("--strip", default="assets/progression_strip.png")
    p.add_argument("--every", type=int, default=1, help="use every Nth epoch")
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--width", type=int, default=640)
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.samples, "epoch_*.png")))[:: args.every]
    if not files:
        raise SystemExit(f"no sample grids found in {args.samples}")

    os.makedirs(os.path.dirname(args.gif) or ".", exist_ok=True)
    frames, thumbs = [], []
    for f in files:
        epoch = os.path.splitext(os.path.basename(f))[0].split("_")[1]
        img = Image.open(f).convert("RGB")
        scale = args.width / img.width
        img = img.resize((args.width, int(img.height * scale)))
        ImageDraw.Draw(img).text((10, 8), f"epoch {int(epoch)}", fill=(255, 255, 0))
        frames.append(img)
        thumbs.append(img.resize((220, int(img.height * 220 / img.width))))

    imageio.mimsave(args.gif, frames, duration=1.0 / args.fps, loop=0)
    print(f"saved {args.gif} ({len(frames)} frames)")

    # A few keyframes side by side (first, middle, last).
    picks = [thumbs[0], thumbs[len(thumbs) // 2], thumbs[-1]]
    strip = Image.new("RGB", (sum(t.width for t in picks) + 20, picks[0].height), (20, 20, 20))
    x = 0
    for t in picks:
        strip.paste(t, (x, 0)); x += t.width + 10
    strip.save(args.strip)
    print(f"saved {args.strip}")


if __name__ == "__main__":
    main()
