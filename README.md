# 🎨 Monet ↔ Photo Style Transfer with a From-Scratch CycleGAN

> Turn ordinary photographs into Monet-style paintings (and back) using a
> Cycle-Consistent GAN implemented **from scratch in PyTorch** — no cloning of the
> official repo, no pretrained weights. Trained end-to-end on a single laptop
> RTX 5060, evaluated quantitatively with FID.

<p align="center">
  <img src="assets/showcase.png" width="85%" alt="Photo to Monet showcase"/>
  <br/>
  <em>Left: real photo &nbsp;→&nbsp; Right: Monet-ized by our generator (test set, unseen during training).</em>
</p>

---

## ✨ Why this version is different

This was the GANForge end-term project. The original submission **downloaded the
official CycleGAN repository and ran a pretrained model** — it demonstrated the
*idea*, but trained nothing and produced no original code or metrics. This
repository rebuilds the project properly:

| | Original end-eval | **This repository** |
|---|---|---|
| Implementation | cloned `junyanz/pytorch-CycleGAN-and-pix2pix` | **written from scratch** (`src/models.py`) |
| Weights | official **pretrained** checkpoint | **trained ourselves** on this machine |
| Generator | — | ResNet-9, reflection padding, instance norm |
| Discriminator | — | 70×70 **PatchGAN** |
| Losses | — | LSGAN + cycle-consistency + **identity** |
| Stability tricks | — | image **replay buffer**, linear LR decay |
| Speed/quality | — | **mixed precision (AMP)** + generator **EMA** |
| Evaluation | "looked good" (qualitative) | **FID** vs the real Monet distribution |
| Reproducibility | notebook of shell commands | CLI scripts, logged losses, checkpoints |

---

## 🧠 How CycleGAN works (the short version)

We want to translate between two **unpaired** image domains:

- **A** = Monet paintings &nbsp;&nbsp; **B** = real photographs

There is no photo that *corresponds* to a given Monet painting, so we cannot use
a pixel-wise supervised loss. CycleGAN solves this with **two** generators and
**two** discriminators tied together by a cycle-consistency constraint.

```
                 G_BA  (photo → Monet)
        photo  ───────────────►  fake Monet
          ▲                          │
          │  G_AB (Monet → photo)    │  G_AB
          └──────────────────────────┘
                 reconstructed photo  ≈  original photo   ← cycle consistency
```

> Domain convention: **A = Monet**, **B = photo**, so `G_AB: Monet→photo` and
> `G_BA: photo→Monet`. The headline "photo → Monet" stylizer is **G_BA**.

### The loss

**1. Adversarial (LSGAN) loss** — each generator must fool the discriminator of
the target domain. We use least-squares form for stable gradients:

```
L_GAN(G_AB, D_B) = E_b[(D_B(b) − 1)²] + E_a[D_B(G_AB(a))²]
```

**2. Cycle-consistency loss** — translating there and back must return the
original image. This is what removes the need for paired data:

```
L_cyc = E_a‖ G_BA(G_AB(a)) − a ‖₁  +  E_b‖ G_AB(G_BA(b)) − b ‖₁
```

**3. Identity loss** — feeding a Monet into the photo→Monet generator should
leave it (almost) unchanged. This anchors the color palette and stops hue shifts:

```
L_id = E_b‖ G_AB(b) − b ‖₁  +  E_a‖ G_BA(a) − a ‖₁
```

**Full objective** (with `λ_cyc = 10`, `λ_id = 5`):

```
L = L_GAN + λ_cyc · L_cyc + λ_id · L_id
```

---

## 🏗️ Architecture

**Generator — ResNet (9 residual blocks)** &nbsp;`src/models.py:ResnetGenerator`
```
c7s1-64 → d128 → d256 → R256 ×9 → u128 → u64 → c7s1-3 → tanh
```
- 7×7 reflection-padded input/output convolutions (fewer edge artifacts)
- 2× stride-2 downsampling → 9 residual blocks at 256 channels → 2× upsampling
- Instance Normalization throughout (per-image stats → better for style transfer)

**Discriminator — 70×70 PatchGAN** &nbsp;`src/models.py:PatchDiscriminator`
- Classifies overlapping 70×70 patches as real/fake instead of the whole image
- Forces locally-correct texture (brushstrokes, color blotches) — exactly what
  defines a painting's *style*

---

## 🚀 Improvements over the vanilla recipe

- **Automatic Mixed Precision (AMP)** — trains at 256×256 using only ~1.2 GB,
  ~2× faster than fp32, leaving the 8 GB card almost idle.
- **Generator EMA** — an exponential moving average of generator weights
  (`decay = 0.999`) is used for sampling/inference → noticeably smoother output.
- **Image replay buffer** (Shrivastava et al.) — discriminators see a history of
  50 past fakes, reducing oscillation.
- **Identity loss** — preserves the original color composition of photos.
- **FID evaluation** — we quantify quality, not just eyeball it.

---

## 📂 Repository structure

```
CycleGAN-Monet-Style-Transfer/
├── src/
│   ├── models.py        # ResNet generator + PatchGAN discriminator (from scratch)
│   ├── dataset.py       # unpaired Monet/photo loader with augmentation
│   ├── utils.py         # replay buffer, LR schedule, sample-grid saver
│   ├── train.py         # full training loop (AMP, EMA, all losses, logging)
│   ├── inference.py     # stylize new images / build comparison grids
│   ├── evaluate_fid.py  # Frechet Inception Distance vs real Monet
│   ├── plot_losses.py   # render loss curves from the CSV log
│   └── make_progression.py  # stitch per-epoch grids into a learning GIF
├── app.py               # interactive Gradio demo (drag a photo → Monet)
├── assets/              # result images, curves & GIFs used in this README
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

```bash
pip install -r requirements.txt

# Download the unpaired Monet/photo dataset (~300 MB)
curl -L -o monet2photo.zip \
  https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/monet2photo.zip
unzip monet2photo.zip -d datasets/
# → datasets/monet2photo/{trainA,trainB,testA,testB}
#   trainA = 1072 Monet paintings, trainB = 6287 photos
```

## 🏋️ Train

```bash
python -m src.train --data datasets/monet2photo --out runs/monet \
    --epochs 30 --decay_epoch 15 --crop_size 256 --max_b 1500
```
Per-epoch sample grids land in `runs/monet/samples/`, checkpoints in
`runs/monet/checkpoints/`, and a loss log in `runs/monet/loss_log.csv`.

## 🖼️ Stylize images

```bash
python -m src.inference \
    --ckpt runs/monet/checkpoints/latest_gen.pt \
    --input datasets/monet2photo/testB \
    --direction photo2monet --out outputs/monet \
    --grid assets/showcase.png --grid_n 6
```

## 📏 Evaluate (FID)

```bash
python -m src.evaluate_fid --ckpt runs/monet/checkpoints/latest_gen.pt \
    --real datasets/monet2photo/trainA \
    --photos datasets/monet2photo/testB --n 200
```

## 🕹️ Interactive demo

A one-command Gradio app — upload any landscape photo and Monet-ize it live:

```bash
python app.py --ckpt runs/monet/checkpoints/latest_gen.pt
# open the printed http://127.0.0.1:7860 URL
```

## 🎞️ Training progression

```bash
python -m src.make_progression --samples runs/monet/samples \
    --gif assets/progression.gif
```

---

## 📈 Results

<!-- RESULTS:START -->
Trained **from scratch for 30 epochs** on a single RTX 5060 Laptop GPU
(~6 min/epoch; LSGAN + cycle + identity loss, AMP, generator EMA, linear LR
decay over the last 15 epochs).

### Quantitative — Fréchet Inception Distance

FID measures how close a set of images is to the **real Monet** distribution
(lower = closer). We compare our stylized photos against the raw photos as a
"do-nothing" baseline, over the **full 751-image test set**:

| Set (n = 751) | FID vs real Monet ↓ |
|---|---|
| Raw photos (baseline floor) | 111.78 |
| **Our CycleGAN (photo → Monet)** | **85.01** |
| **Improvement** | **24.0 % closer to the Monet distribution** |

The generator moves photographs a quarter of the way to the real Monet
distribution without ever seeing a paired example.

### Qualitative — photo → Monet

<p align="center">
  <img src="assets/showcase.png" width="80%" alt="Photo to Monet comparison grid"/>
  <br/><em>Left: unseen test photo &nbsp;→&nbsp; Right: our generator's Monet rendering.</em>
</p>

### Training progression

The same fixed validation images, stylized after every epoch — the model
visibly learns Monet's palette and brushwork over training:

<p align="center">
  <img src="assets/progression.gif" width="70%" alt="Training progression GIF"/>
</p>

### Loss curves

<p align="center">
  <img src="assets/loss_curves.png" width="95%" alt="Training loss curves"/>
</p>

Generator and discriminator stay in stable adversarial balance throughout — no
mode collapse — while the cycle- and identity-consistency terms decay smoothly,
confirming the translations remain faithful to the input content.

> Reproduce: `python -m src.evaluate_fid --ckpt runs/monet/checkpoints/latest_gen.pt --real datasets/monet2photo/trainA --photos datasets/monet2photo/testB --n 751`
<!-- RESULTS:END -->

---

## ⚠️ Limitations & future work

- Trained at 256×256 on a photo subset for ~3 hours; longer training / the full
  6.3k-photo set would sharpen results further.
- CycleGAN edits global texture/color well but can struggle with large geometric
  change (it is style transfer, not object transfiguration).
- Future: multi-artist conditioning (Van Gogh, Cézanne), 512px with a perceptual
  loss, and a small Gradio demo for live webcam stylization.

---

## 📚 References

1. J. Zhu, T. Park, P. Isola, A. Efros. *Unpaired Image-to-Image Translation
   using Cycle-Consistent Adversarial Networks.* ICCV 2017.
2. X. Mao et al. *Least Squares Generative Adversarial Networks.* ICCV 2017.
3. A. Shrivastava et al. *Learning from Simulated and Unsupervised Images through
   Adversarial Training.* CVPR 2017.
4. Dataset: `monet2photo` from the official CycleGAN project.

---

<p align="center"><sub>Built for the GANForge (ACA Summer Project) end-term — rebuilt from scratch, trained, and measured.</sub></p>
