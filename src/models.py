"""
CycleGAN model definitions — implemented from scratch.

Two networks make up CycleGAN:
  * Generator  : a ResNet-based encoder/transformer/decoder that maps an image
                 from one domain to the other (G: photo->monet, F: monet->photo).
  * Discriminator : a 70x70 PatchGAN that classifies overlapping image patches
                    as real/fake instead of producing a single scalar. This
                    pushes the generator to get *local* texture right, which is
                    exactly what matters for style transfer.

Reference: Zhu et al., "Unpaired Image-to-Image Translation using
Cycle-Consistent Adversarial Networks" (ICCV 2017).
"""

import torch
import torch.nn as nn


def weights_init_normal(m):
    """Init conv/norm weights from N(0, 0.02) as in the CycleGAN paper."""
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if hasattr(m, "bias") and m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)
    elif classname.find("InstanceNorm") != -1:
        if m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)


class ResidualBlock(nn.Module):
    """Two 3x3 conv layers with a reflection-padded skip connection."""

    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)


class ResnetGenerator(nn.Module):
    """c7s1-64, d128, d256, R256 x n_blocks, u128, u64, c7s1-3 (the paper's G)."""

    def __init__(self, in_channels=3, out_channels=3, n_residual_blocks=9, base=64):
        super().__init__()

        # Initial 7x7 convolution
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, base, 7),
            nn.InstanceNorm2d(base),
            nn.ReLU(inplace=True),
        ]

        # Downsampling (two stride-2 convs)
        curr = base
        for _ in range(2):
            model += [
                nn.Conv2d(curr, curr * 2, 3, stride=2, padding=1),
                nn.InstanceNorm2d(curr * 2),
                nn.ReLU(inplace=True),
            ]
            curr *= 2

        # Transformation (residual blocks)
        for _ in range(n_residual_blocks):
            model += [ResidualBlock(curr)]

        # Upsampling (two fractionally-strided convs)
        for _ in range(2):
            model += [
                nn.ConvTranspose2d(curr, curr // 2, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(curr // 2),
                nn.ReLU(inplace=True),
            ]
            curr //= 2

        # Output 7x7 convolution -> tanh in [-1, 1]
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(base, out_channels, 7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN: outputs an NxN grid of real/fake logits."""

    def __init__(self, in_channels=3, base=64):
        super().__init__()

        def block(in_c, out_c, normalize=True, stride=2):
            layers = [nn.Conv2d(in_c, out_c, 4, stride=stride, padding=1)]
            if normalize:
                layers.append(nn.InstanceNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(in_channels, base, normalize=False),  # 64
            *block(base, base * 2),                       # 128
            *block(base * 2, base * 4),                   # 256
            *block(base * 4, base * 8, stride=1),         # 512
            nn.Conv2d(base * 8, 1, 4, padding=1),         # 1-channel patch map
        )

    def forward(self, x):
        return self.model(x)
