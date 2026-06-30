"""Training utilities: image replay buffer, LR schedule, sample grids."""

import random

import torch
from torchvision.utils import make_grid, save_image


class ReplayBuffer:
    """Shrivastava et al. history buffer.

    Discriminators are updated using a history of 50 previously generated
    images rather than only the latest one. This reduces oscillation and
    keeps the discriminator from forgetting old generator artifacts.
    """

    def __init__(self, max_size=50):
        self.max_size = max_size
        self.data = []

    def push_and_pop(self, data):
        out = []
        for element in data.detach():
            element = torch.unsqueeze(element, 0)
            if len(self.data) < self.max_size:
                self.data.append(element)
                out.append(element)
            elif random.uniform(0, 1) > 0.5:
                i = random.randint(0, self.max_size - 1)
                out.append(self.data[i].clone())
                self.data[i] = element
            else:
                out.append(element)
        return torch.cat(out)


class LinearLambdaLR:
    """Keep LR constant for `decay_start` epochs, then decay linearly to 0."""

    def __init__(self, n_epochs, decay_start):
        assert n_epochs > decay_start, "decay must start before training ends"
        self.n_epochs = n_epochs
        self.decay_start = decay_start

    def step(self, epoch):
        if epoch < self.decay_start:
            return 1.0
        return 1.0 - (epoch - self.decay_start) / (self.n_epochs - self.decay_start)


@torch.no_grad()
def save_sample_grid(G_AB, G_BA, batch, path, device):
    """Save a real-A | fake-B | real-B | fake-A comparison grid in [0,1]."""
    G_AB.eval()
    G_BA.eval()
    real_a = batch["A"].to(device)
    real_b = batch["B"].to(device)
    fake_b = G_AB(real_a)
    fake_a = G_BA(real_b)

    def denorm(x):
        return (x * 0.5 + 0.5).clamp(0, 1)

    grid = torch.cat([denorm(real_a), denorm(fake_b), denorm(real_b), denorm(fake_a)], 0)
    save_image(make_grid(grid, nrow=real_a.size(0)), path)
    G_AB.train()
    G_BA.train()
