"""Plot the training loss curves from loss_log.csv."""

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="runs/monet/loss_log.csv")
    p.add_argument("--out", default="assets/loss_curves.png")
    args = p.parse_args()

    step, g, d, gan, cyc, idl = [], [], [], [], [], []
    with open(args.log) as f:
        for k, row in enumerate(csv.DictReader(f)):
            step.append(k)
            g.append(float(row["loss_G"]))
            d.append(float(row["loss_D"]))
            gan.append(float(row["loss_gan"]))
            cyc.append(float(row["loss_cycle"]))
            idl.append(float(row["loss_id"]))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(step, g, label="G total", color="#1f77b4")
    ax[0].plot(step, d, label="D total", color="#d62728")
    ax[0].set_title("Generator vs Discriminator loss")
    ax[0].set_xlabel("logged step (every 100 iters)"); ax[0].legend(); ax[0].grid(alpha=.3)

    ax[1].plot(step, gan, label="adversarial", color="#2ca02c")
    ax[1].plot(step, cyc, label="cycle (x1)", color="#ff7f0e")
    ax[1].plot(step, idl, label="identity (x1)", color="#9467bd")
    ax[1].set_title("Generator loss components")
    ax[1].set_xlabel("logged step (every 100 iters)"); ax[1].legend(); ax[1].grid(alpha=.3)

    fig.tight_layout()
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
