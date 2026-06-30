"""Run a trained generator on photos (or Monet paintings) and save results.

Examples:
    # Stylize every test photo into Monet:
    python -m src.inference --ckpt runs/monet/checkpoints/latest_gen.pt \
        --input datasets/monet2photo/testB --direction photo2monet --out outputs/monet

    # Build a side-by-side comparison grid for the README:
    python -m src.inference --ckpt runs/monet/checkpoints/latest_gen.pt \
        --input datasets/monet2photo/testB --direction photo2monet \
        --grid outputs/showcase.png --grid_n 6
"""

import argparse
import glob
import os

import torch
from PIL import Image
import torchvision.transforms as T
from torchvision.utils import make_grid, save_image

from .models import ResnetGenerator


def load_generator(ckpt_path, direction, device, n_blocks=9):
    ck = torch.load(ckpt_path, map_location=device)
    # Dataset domains: A = Monet, B = photo. So G_AB: Monet->photo and
    # G_BA: photo->Monet. The photo->Monet stylizer is therefore G_BA.
    key = "G_BA_ema" if direction == "photo2monet" else "G_AB_ema"
    if key not in ck:  # fall back to a full checkpoint
        key = "G_BA" if direction == "photo2monet" else "G_AB"
    G = ResnetGenerator(n_residual_blocks=n_blocks).to(device)
    G.load_state_dict(ck[key])
    G.eval()
    return G


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--input", required=True, help="image file or folder")
    p.add_argument("--direction", choices=["photo2monet", "monet2photo"], default="photo2monet")
    p.add_argument("--out", default="outputs")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--grid", default=None, help="optional path to save a comparison grid")
    p.add_argument("--grid_n", type=int, default=6)
    p.add_argument("--n_blocks", type=int, default=9)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    G = load_generator(args.ckpt, args.direction, device, args.n_blocks)

    tf = T.Compose([
        T.Resize(args.size, T.InterpolationMode.BICUBIC),
        T.CenterCrop(args.size),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    denorm = lambda x: (x * 0.5 + 0.5).clamp(0, 1)

    if os.path.isdir(args.input):
        files = sorted(f for f in glob.glob(os.path.join(args.input, "*"))
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
    else:
        files = [args.input]

    os.makedirs(args.out, exist_ok=True)
    pairs = []
    with torch.no_grad():
        for f in files:
            img = tf(Image.open(f).convert("RGB")).unsqueeze(0).to(device)
            fake = G(img)
            name = os.path.splitext(os.path.basename(f))[0]
            save_image(denorm(fake), os.path.join(args.out, f"{name}_styled.png"))
            if args.grid and len(pairs) < args.grid_n:
                pairs.append((denorm(img.squeeze(0).cpu()), denorm(fake.squeeze(0).cpu())))
    print(f"Saved {len(files)} stylized images to {args.out}")

    if args.grid and pairs:
        rows = []
        for real, fake in pairs:
            rows.extend([real, fake])
        grid = make_grid(torch.stack(rows), nrow=2)  # input | output per row
        os.makedirs(os.path.dirname(args.grid) or ".", exist_ok=True)
        save_image(grid, args.grid)
        print(f"Saved comparison grid -> {args.grid}")


if __name__ == "__main__":
    main()
