"""The fault training rival: the same seven iTransformers and readings, but half of the training windows are damaged and no sensor is hidden."""

from __future__ import annotations

import torch

from src.repair_v5 import system as v5
from src.repair_v5.forecasters import Informed
from src.repair_v6.system import left_out


def train_on_faults(clean, see, working, relations, rng, epochs=14, rate=5e-4, batch=64):
    net = Informed("iTransformer")
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        net.train()
        x = see(clean, rng)
        broken = v5.damage(x, torch.randint(working, (len(x),), generator=rng), relations, rng).now
        x = x.replace(now=torch.where(torch.rand(len(x), 1, 1, generator=rng) < 0.5, broken, x.now))
        for i in torch.randperm(len(x), generator=rng).split(batch):
            loss = (net(x[i]) - clean.future[i]).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        schedule.step()
    return net.eval()


def seven_on_faults(clean, see, working, relations, rng, folds=6):
    """One network on all windows and six that each leave a block out, as in version 6."""
    parts = [clean] + [clean[rest] for _, rest in left_out(clean, folds)]
    return [train_on_faults(c, see, working, relations, rng) for c in parts]
