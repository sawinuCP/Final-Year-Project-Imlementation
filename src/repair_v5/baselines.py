"""Methods that get exactly the same readings as v5, including the trusted days."""

from __future__ import annotations

import copy

import torch
from torch import nn

from src.repair_v3.task import HORIZON
from src.repair_v4 import finder as v4_finder

from .system import damage, solve


class FadedMemory:
    """The old reading, pulled towards the long-run average by an amount that depends on its age (as in GRU-D)."""

    def __init__(self, b):
        old = b.ref[:, -1:]
        self.weight = solve(torch.cat([old, old * b.age[:, None] / 90], 1), b.future.mean(1, keepdim=True), 1e-3)

    def __call__(self, b):
        old = b.ref[:, -1:]
        return (torch.cat([old, old * b.age[:, None] / 90], 1) @ self.weight).expand(-1, HORIZON)


class Network(nn.Module):
    """A plain network on the same inputs. With ``faults`` it practises on damaged windows (fault training)."""

    def __init__(self, sensors, width=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(24 * sensors * 2 + sensors + 1, width), nn.GELU(), nn.Dropout(0.2),
                                  nn.Linear(width, width), nn.GELU(), nn.Dropout(0.2), nn.Linear(width, HORIZON))

    def forward(self, b):
        ref = b.ref
        shapes = [(x - ref[:, None]).unflatten(1, (24, 4)).mean(2).flatten(1) for x in (b.now, b.old)]
        return ref[:, -1:] + self.body(torch.cat([*shapes, ref, b.age[:, None] / 90], 1))


def train_network(clean, early, see, working, rng, faults, epochs=25):
    seen = see(clean, rng)
    relations = v4_finder.Relations(seen.now - seen.ref[:, None]), v4_finder.Relations(seen.now)

    def practise(b):
        x = see(b, rng)
        if not faults:
            return x
        broken = damage(x, torch.randint(working, (len(b),), generator=rng), relations, rng)
        return x.replace(now=torch.where(torch.rand(len(b), 1, 1, generator=rng) < 0.5, broken.now, x.now))

    net = Network(clean.now.shape[2])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    check, best, keep = practise(early), float("inf"), None
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(clean), generator=rng).split(128):
            loss = (net(practise(clean[i])) - clean.future[i]).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            score = (net(check) - early.future).square().mean().item()
        if score < best:
            best, keep = score, copy.deepcopy(net.state_dict())
    net.load_state_dict(keep)
    return net.eval()
