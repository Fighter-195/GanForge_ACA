"""Unpaired image dataset for CycleGAN.

Returns one image from each domain per index. Domain A (Monet paintings) and
domain B (photos) have different sizes, so domain B is indexed with a random
offset to decorrelate the pairing — there is no ground-truth correspondence.
"""

import os
import random
import glob

from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


def _is_image(path):
    return path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))


def build_transforms(load_size, crop_size, train=True):
    if train:
        return T.Compose([
            T.Resize(load_size, T.InterpolationMode.BICUBIC),
            T.RandomCrop(crop_size),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
    return T.Compose([
        T.Resize(crop_size, T.InterpolationMode.BICUBIC),
        T.CenterCrop(crop_size),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


class UnpairedDataset(Dataset):
    def __init__(self, root, mode="train", load_size=143, crop_size=128,
                 max_a=None, max_b=None, train=True):
        self.transform = build_transforms(load_size, crop_size, train=train)

        self.files_a = sorted(p for p in glob.glob(os.path.join(root, f"{mode}A", "*")) if _is_image(p))
        self.files_b = sorted(p for p in glob.glob(os.path.join(root, f"{mode}B", "*")) if _is_image(p))

        if not self.files_a or not self.files_b:
            raise FileNotFoundError(
                f"Could not find {mode}A / {mode}B images under {root}. "
                f"found A={len(self.files_a)} B={len(self.files_b)}"
            )

        # Optional subsampling to keep epoch time reasonable on a laptop GPU.
        if max_a:
            self.files_a = self.files_a[:max_a]
        if max_b:
            random.seed(42)
            self.files_b = random.sample(self.files_b, min(max_b, len(self.files_b)))

    def __len__(self):
        return max(len(self.files_a), len(self.files_b))

    def _load(self, path):
        return self.transform(Image.open(path).convert("RGB"))

    def __getitem__(self, index):
        a = self._load(self.files_a[index % len(self.files_a)])
        # Random B keeps the pairing unpaired across epochs.
        b = self._load(self.files_b[random.randint(0, len(self.files_b) - 1)])
        return {"A": a, "B": b}
