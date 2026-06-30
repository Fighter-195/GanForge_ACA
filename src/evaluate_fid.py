"""Quantitative evaluation via Frechet Inception Distance (FID).

We measure how close our *generated* Monet images (stylized from real test
photos) are to the distribution of *real* Monet paintings. Lower FID = the
generator's output statistics match real Monet more closely.

    python -m src.evaluate_fid --ckpt runs/monet/checkpoints/latest_gen.pt \
        --real datasets/monet2photo/trainA \
        --photos datasets/monet2photo/testB --n 200

Requires `torchmetrics` (pip install torchmetrics). On first run it downloads
the InceptionV3 weights used by the FID metric.
"""

import argparse
import glob
import os

import torch
from PIL import Image
import torchvision.transforms as T

from .models import ResnetGenerator


def _load_uint8(path, size):
    tf = T.Compose([T.Resize(size, T.InterpolationMode.BICUBIC), T.CenterCrop(size), T.ToTensor()])
    return (tf(Image.open(path).convert("RGB")) * 255).to(torch.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--real", required=True, help="folder of real Monet paintings (trainA)")
    p.add_argument("--photos", required=True, help="folder of real photos to stylize (testB)")
    p.add_argument("--n", type=int, default=200, help="images per set")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--n_blocks", type=int, default=9)
    args = p.parse_args()

    from torchmetrics.image.fid import FrechetInceptionDistance

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Two metrics share the same real-Monet reference statistics:
    #   fid_model    : our stylized output  vs real Monet
    #   fid_baseline : raw (unstyled) photos vs real Monet  (the "do nothing" floor)
    fid_model = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    fid_baseline = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

    real_files = sorted(glob.glob(os.path.join(args.real, "*")))[: args.n]
    for f in real_files:
        u8 = _load_uint8(f, args.size).unsqueeze(0).to(device)
        fid_model.update(u8, real=True)
        fid_baseline.update(u8, real=True)

    ck = torch.load(args.ckpt, map_location=device)
    G = ResnetGenerator(n_residual_blocks=args.n_blocks).to(device)
    # A = Monet, B = photo  ->  photo->Monet stylizer is G_BA.
    G.load_state_dict(ck.get("G_BA_ema", ck.get("G_BA")))
    G.eval()

    norm = T.Compose([T.Resize(args.size, T.InterpolationMode.BICUBIC), T.CenterCrop(args.size),
                      T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])
    photo_files = sorted(glob.glob(os.path.join(args.photos, "*")))[: args.n]
    with torch.no_grad():
        for f in photo_files:
            raw = _load_uint8(f, args.size).unsqueeze(0).to(device)
            fid_baseline.update(raw, real=False)            # unstyled photo
            img = norm(Image.open(f).convert("RGB")).unsqueeze(0).to(device)
            fake = G(img)
            fake_u8 = ((fake * 0.5 + 0.5).clamp(0, 1) * 255).to(torch.uint8)
            fid_model.update(fake_u8, real=False)            # stylized photo

    s_model = fid_model.compute().item()
    s_base = fid_baseline.compute().item()
    drop = 100 * (s_base - s_model) / s_base
    print(f"Real Monet images          : {len(real_files)}")
    print(f"Photos stylized / measured : {len(photo_files)}")
    print(f"FID  unstyled photos       : {s_base:.2f}   (baseline floor)")
    print(f"FID  our CycleGAN          : {s_model:.2f}   (lower = closer to Monet)")
    print(f"Improvement                : {drop:.1f}%  closer to the Monet distribution")


if __name__ == "__main__":
    main()
