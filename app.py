"""Interactive Gradio demo: drop in a photo, get a Monet painting back.

    python app.py --ckpt runs/monet/checkpoints/latest_gen.pt

Then open the printed local URL in a browser.
"""

import argparse

import gradio as gr
import torch
from PIL import Image
import torchvision.transforms as T

from src.models import ResnetGenerator

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_generators(ckpt_path, n_blocks=9):
    ck = torch.load(ckpt_path, map_location=DEVICE)
    # A = Monet, B = photo  ->  G_BA: photo->Monet, G_AB: Monet->photo
    g_photo2monet = ResnetGenerator(n_residual_blocks=n_blocks).to(DEVICE).eval()
    g_monet2photo = ResnetGenerator(n_residual_blocks=n_blocks).to(DEVICE).eval()
    g_photo2monet.load_state_dict(ck.get("G_BA_ema", ck.get("G_BA")))
    g_monet2photo.load_state_dict(ck.get("G_AB_ema", ck.get("G_AB")))
    return {"Photo → Monet": g_photo2monet, "Monet → Photo": g_monet2photo}


def build_demo(generators, size=256):
    to_tensor = T.Compose([
        T.Resize(size, T.InterpolationMode.BICUBIC),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize((0.5,) * 3, (0.5,) * 3),
    ])

    @torch.no_grad()
    def run(image, direction):
        if image is None:
            return None
        x = to_tensor(image.convert("RGB")).unsqueeze(0).to(DEVICE)
        y = generators[direction](x)
        y = (y.squeeze(0).cpu() * 0.5 + 0.5).clamp(0, 1)
        return T.ToPILImage()(y)

    with gr.Blocks(title="CycleGAN — Monet Style Transfer") as demo:
        gr.Markdown(
            "# 🎨 Monet Style Transfer (CycleGAN, trained from scratch)\n"
            "Upload a landscape photo and turn it into a Monet-style painting.")
        with gr.Row():
            inp = gr.Image(type="pil", label="Input")
            out = gr.Image(type="pil", label="Output")
        direction = gr.Radio(list(generators), value="Photo → Monet", label="Direction")
        gr.Button("Stylize", variant="primary").click(run, [inp, direction], out)
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/monet/checkpoints/latest_gen.pt")
    p.add_argument("--n_blocks", type=int, default=9)
    p.add_argument("--share", action="store_true")
    args = p.parse_args()

    generators = load_generators(args.ckpt, args.n_blocks)
    build_demo(generators).launch(share=args.share)


if __name__ == "__main__":
    main()
