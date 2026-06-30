"""Train CycleGAN from scratch on monet2photo.

Improvements over the vanilla recipe:
  * LSGAN (MSE) adversarial loss for stable training.
  * Identity loss to preserve color/composition (important for Monet).
  * Image replay buffer for the discriminators.
  * Linear LR decay schedule.
  * Automatic mixed precision (AMP) so 256x256 fits comfortably on 8 GB.
  * Exponential moving average (EMA) of generator weights for cleaner samples.
  * CSV loss logging + per-epoch sample grids and checkpoints.

Run:
    python -m src.train --data datasets/monet2photo --epochs 40 --decay_epoch 25
"""

import argparse
import copy
import csv
import itertools
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .models import ResnetGenerator, PatchDiscriminator, weights_init_normal
from .dataset import UnpairedDataset
from .utils import ReplayBuffer, LinearLambdaLR, save_sample_grid


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datasets/monet2photo")
    p.add_argument("--out", default="runs/monet")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--decay_epoch", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--crop_size", type=int, default=256)
    p.add_argument("--load_size", type=int, default=286)
    p.add_argument("--n_blocks", type=int, default=9)
    p.add_argument("--lambda_cycle", type=float, default=10.0)
    p.add_argument("--lambda_id", type=float, default=5.0)
    p.add_argument("--max_a", type=int, default=None, help="cap on Monet images")
    p.add_argument("--max_b", type=int, default=2000, help="cap on photo images")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--sample_every", type=int, default=1, help="epochs")
    p.add_argument("--ckpt_every", type=int, default=5, help="epochs")
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--resume", default=None)
    return p.parse_args()


@torch.no_grad()
def ema_update(ema_model, model, decay):
    for e, m in zip(ema_model.parameters(), model.parameters()):
        e.mul_(decay).add_(m, alpha=1 - decay)
    for e, m in zip(ema_model.buffers(), model.buffers()):
        e.copy_(m)


def main():
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "checkpoints"), exist_ok=True)
    use_amp = (not args.no_amp) and device == "cuda"

    # --- Networks. Domains: A = Monet, B = photo.
    #     G_AB: Monet->photo,  G_BA: photo->Monet (the stylizer we showcase). ---
    G_AB = ResnetGenerator(n_residual_blocks=args.n_blocks).to(device)
    G_BA = ResnetGenerator(n_residual_blocks=args.n_blocks).to(device)
    D_A = PatchDiscriminator().to(device)   # judges Monet (domain A)
    D_B = PatchDiscriminator().to(device)   # judges photos (domain B)
    for net in (G_AB, G_BA, D_A, D_B):
        net.apply(weights_init_normal)

    G_AB_ema = copy.deepcopy(G_AB).eval()
    G_BA_ema = copy.deepcopy(G_BA).eval()
    for p in itertools.chain(G_AB_ema.parameters(), G_BA_ema.parameters()):
        p.requires_grad_(False)

    # --- Losses ---
    criterion_gan = nn.MSELoss()      # LSGAN
    criterion_cycle = nn.L1Loss()
    criterion_id = nn.L1Loss()

    # --- Optimizers ---
    opt_G = torch.optim.Adam(itertools.chain(G_AB.parameters(), G_BA.parameters()),
                             lr=args.lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(itertools.chain(D_A.parameters(), D_B.parameters()),
                             lr=args.lr, betas=(0.5, 0.999))

    sched = LinearLambdaLR(args.epochs, args.decay_epoch)
    sch_G = torch.optim.lr_scheduler.LambdaLR(opt_G, sched.step)
    sch_D = torch.optim.lr_scheduler.LambdaLR(opt_D, sched.step)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # --- Data ---
    ds = UnpairedDataset(args.data, "train", load_size=args.load_size,
                         crop_size=args.crop_size, max_a=args.max_a, max_b=args.max_b)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=True, drop_last=True)
    # Fixed validation batch for consistent visual tracking.
    val_ds = UnpairedDataset(args.data, "test", crop_size=args.crop_size, train=False)
    fixed = {k: torch.stack([val_ds[i][k] for i in range(4)]) for k in ("A", "B")}

    buf_A, buf_B = ReplayBuffer(), ReplayBuffer()

    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device)
        G_AB.load_state_dict(ck["G_AB"]); G_BA.load_state_dict(ck["G_BA"])
        D_A.load_state_dict(ck["D_A"]); D_B.load_state_dict(ck["D_B"])
        G_AB_ema.load_state_dict(ck["G_AB_ema"]); G_BA_ema.load_state_dict(ck["G_BA_ema"])
        opt_G.load_state_dict(ck["opt_G"]); opt_D.load_state_dict(ck["opt_D"])
        start_epoch = ck["epoch"] + 1
        # Fast-forward the LR schedulers so the linear decay continues from the
        # right point instead of restarting at the full learning rate. (Older
        # checkpoints don't store scheduler state, so we replay the steps.)
        if "sch_G" in ck and "sch_D" in ck:
            sch_G.load_state_dict(ck["sch_G"]); sch_D.load_state_dict(ck["sch_D"])
        else:
            for _ in range(start_epoch):
                sch_G.step(); sch_D.step()
        print(f"Resumed from {args.resume} at epoch {start_epoch}, lr={sch_G.get_last_lr()[0]:.2e}")

    log_path = os.path.join(args.out, "loss_log.csv")
    if start_epoch == 0:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "iter", "loss_G", "loss_D",
                                    "loss_gan", "loss_cycle", "loss_id"])

    print(f"device={device} amp={use_amp} crop={args.crop_size} "
          f"iters/epoch={len(loader)} epochs={args.epochs}")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        for i, batch in enumerate(loader):
            real_A = batch["A"].to(device, non_blocking=True)
            real_B = batch["B"].to(device, non_blocking=True)

            # ---------------- Train generators ----------------
            opt_G.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                # Identity: G_AB applied to a real Monet should be ~unchanged.
                loss_id = (criterion_id(G_AB(real_B), real_B) +
                           criterion_id(G_BA(real_A), real_A)) * 0.5

                fake_B = G_AB(real_A)   # Monet -> photo
                fake_A = G_BA(real_B)   # photo -> Monet

                # Adversarial (fool the discriminators)
                valid_B = torch.ones_like(D_B(fake_B))
                valid_A = torch.ones_like(D_A(fake_A))
                loss_gan = (criterion_gan(D_B(fake_B), valid_B) +
                            criterion_gan(D_A(fake_A), valid_A)) * 0.5

                # Cycle consistency
                loss_cycle = (criterion_cycle(G_BA(fake_B), real_A) +
                              criterion_cycle(G_AB(fake_A), real_B)) * 0.5

                loss_G = loss_gan + args.lambda_cycle * loss_cycle + args.lambda_id * loss_id

            scaler.scale(loss_G).backward()
            scaler.step(opt_G)

            # ---------------- Train discriminators ----------------
            opt_D.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                # D_A judges Monet (real_A real, buffered fake_A fake)
                fake_A_ = buf_A.push_and_pop(fake_A)
                pred_real_A = D_A(real_A)
                pred_fake_A = D_A(fake_A_)
                loss_D_A = (criterion_gan(pred_real_A, torch.ones_like(pred_real_A)) +
                            criterion_gan(pred_fake_A, torch.zeros_like(pred_fake_A))) * 0.5

                fake_B_ = buf_B.push_and_pop(fake_B)
                pred_real_B = D_B(real_B)
                pred_fake_B = D_B(fake_B_)
                loss_D_B = (criterion_gan(pred_real_B, torch.ones_like(pred_real_B)) +
                            criterion_gan(pred_fake_B, torch.zeros_like(pred_fake_B))) * 0.5
                loss_D = loss_D_A + loss_D_B

            scaler.scale(loss_D).backward()
            scaler.step(opt_D)
            scaler.update()

            ema_update(G_AB_ema, G_AB, args.ema_decay)
            ema_update(G_BA_ema, G_BA, args.ema_decay)

            if i % 100 == 0:
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([epoch, i, f"{loss_G.item():.4f}",
                                            f"{loss_D.item():.4f}", f"{loss_gan.item():.4f}",
                                            f"{loss_cycle.item():.4f}", f"{loss_id.item():.4f}"])
                print(f"[{epoch}/{args.epochs}] it {i}/{len(loader)} "
                      f"G {loss_G.item():.3f} D {loss_D.item():.3f} "
                      f"(gan {loss_gan.item():.3f} cyc {loss_cycle.item():.3f} id {loss_id.item():.3f})")

        sch_G.step()
        sch_D.step()
        dt = time.time() - t0
        print(f"== epoch {epoch} done in {dt/60:.1f} min, lr={sch_G.get_last_lr()[0]:.2e} ==")

        if epoch % args.sample_every == 0 or epoch == args.epochs - 1:
            save_sample_grid(G_AB_ema, G_BA_ema, fixed,
                             os.path.join(args.out, "samples", f"epoch_{epoch:03d}.png"), device)

        if epoch % args.ckpt_every == 0 or epoch == args.epochs - 1:
            torch.save({
                "epoch": epoch,
                "G_AB": G_AB.state_dict(), "G_BA": G_BA.state_dict(),
                "D_A": D_A.state_dict(), "D_B": D_B.state_dict(),
                "G_AB_ema": G_AB_ema.state_dict(), "G_BA_ema": G_BA_ema.state_dict(),
                "opt_G": opt_G.state_dict(), "opt_D": opt_D.state_dict(),
                "sch_G": sch_G.state_dict(), "sch_D": sch_D.state_dict(),
                "args": vars(args),
            }, os.path.join(args.out, "checkpoints", f"ckpt_{epoch:03d}.pt"))
            # Also keep a small generator-only file for inference.
            torch.save({"G_AB_ema": G_AB_ema.state_dict(), "G_BA_ema": G_BA_ema.state_dict(),
                        "args": vars(args)},
                       os.path.join(args.out, "checkpoints", "latest_gen.pt"))

    print("Training complete.")


if __name__ == "__main__":
    main()
