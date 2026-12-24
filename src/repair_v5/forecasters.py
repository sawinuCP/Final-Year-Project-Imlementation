"""Established forecasters, written from their papers, for the benchmark comparison.

``Published`` versions see the current window only, as in the papers. ``Informed`` versions get exactly the
readings version 5 gets: the current window, the trusted week of every sensor, and its age.
"""

from __future__ import annotations

import copy

import torch
from torch import nn

from src.repair_v4 import finder as v4_finder

from .system import damage

HORIZON = 96


def trend(x, width=25):
    """Moving average over time of [n, channels, hours], with repeated ends (DLinear)."""
    pad = torch.cat([x[..., :1].expand(*x.shape[:-1], width // 2), x, x[..., -1:].expand(*x.shape[:-1], width // 2)], -1)
    return pad.unfold(-1, width, 1).mean(-1)


class DLinear(nn.Module):
    def __init__(self, channels, hours, extra=0, d=None):
        super().__init__()
        self.slow, self.fast = nn.Linear(channels * hours + extra, HORIZON), nn.Linear(channels * hours, HORIZON)

    def forward(self, x, extra):
        slow = trend(x)
        return self.slow(torch.cat([slow.flatten(1), extra], 1)) + self.fast((x - slow).flatten(1))


def encoder(d, layers, dropout, heads=4):
    layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, activation="gelu")
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class PatchTST(nn.Module):
    """Patches of every channel pass through one shared encoder."""

    def __init__(self, channels, hours, extra=0, d=16, patch=16, stride=8, dropout=0.3):
        super().__init__()
        self.patch, self.stride = patch, stride
        n = (hours - patch) // stride + 2                             # the end is padded by one stride, as in the paper
        self.embed, self.place = nn.Linear(patch, d), nn.Parameter(0.02 * torch.randn(1, n, d))
        self.body = encoder(d, 3, dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels * n * d + extra, HORIZON))

    def forward(self, x, extra):
        p = torch.cat([x, x[..., -1:].expand(*x.shape[:-1], self.stride)], -1).unfold(-1, self.patch, self.stride)
        z = self.body(self.embed(p).flatten(0, 1) + self.place)
        return self.head(torch.cat([z.reshape(len(x), -1), extra], 1))


class ITransformer(nn.Module):
    """One token per channel, attention between channels. The last channel's token gives the forecast."""

    def __init__(self, channels, hours, extra=0, d=128, dropout=0.1):
        super().__init__()
        self.embed, self.known = nn.Linear(hours, d), nn.Linear(extra, d) if extra else None
        self.body, self.head = encoder(d, 2, dropout, 8), nn.Linear(d, HORIZON)

    def forward(self, x, extra):
        z = self.embed(x)
        if self.known is not None:
            z = torch.cat([self.known(extra)[:, None], z], 1)
        return self.head(self.body(z)[:, -1])


KINDS = {"DLinear": DLinear, "PatchTST": PatchTST, "iTransformer": ITransformer}


class Published(nn.Module):
    """As in the papers. DLinear and PatchTST treat channels separately, so only the target's history counts."""

    def __init__(self, kind, sensors=7, hours=96):
        super().__init__()
        self.alone, self.normalise = kind != "iTransformer", kind != "DLinear"
        self.net = KINDS[kind](1 if self.alone else sensors, hours)

    def forward(self, b):
        x = b.now[..., -1:] if self.alone else b.now
        x = x.transpose(1, 2)
        mean, size = x.mean(2, keepdim=True), (x.var(2, keepdim=True, unbiased=False) + 1e-5).sqrt()
        if not self.normalise:
            return self.net(x, x.new_zeros(len(x), 0))
        return self.net((x - mean) / size, x.new_zeros(len(x), 0)) * size[:, -1] + mean[:, -1]


class Informed(nn.Module):
    """The same networks on version 5's readings. They predict the change since the trusted week."""

    def __init__(self, kind, sensors=7, hours=96):
        super().__init__()
        self.net = KINDS[kind](2 * sensors, hours, sensors + 1)

    def forward(self, b):
        ref = b.ref
        x = torch.cat([b.now - ref[:, None], b.old - ref[:, None]], 2)
        x = torch.cat([x[..., :6], x[..., 7:], x[..., 6:7]], 2)       # the target sensor now comes last
        return ref[:, -1:] + self.net(x.transpose(1, 2), torch.cat([ref, b.age[:, None] / 90], 1))


def train(net, clean, val, see, working, rng, faults=False, rate=1e-3, epochs=30, patience=5):
    """Adam with early stopping on the validation period. With ``faults``, half of all windows are damaged."""
    seen = see(clean, rng)
    relations = v4_finder.Relations(seen.now - seen.ref[:, None]), v4_finder.Relations(seen.now)

    def practise(b):
        x = see(b, rng)
        if not faults:
            return x
        broken = damage(x, torch.randint(working, (len(b),), generator=rng), relations, rng)
        return x.replace(now=torch.where(torch.rand(len(b), 1, 1, generator=rng) < 0.5, broken.now, x.now))

    opt = torch.optim.Adam(net.parameters(), lr=rate)
    check, best, keep, wait = practise(val), float("inf"), None, 0
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(clean), generator=rng).split(64):
            loss = (net(practise(clean[i])) - clean.future[i]).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        score = (predict(net, check) - val.future).square().mean().item()
        if score < best:
            best, keep, wait = score, copy.deepcopy(net.state_dict()), 0
        elif (wait := wait + 1) >= patience:
            break
    net.load_state_dict(keep)
    return net.eval(), best


def best_of(make, *data, rates=(1e-3, 1e-4), **options):
    """Learning rate chosen on the validation period."""
    return min((train(make(), *data, rate=r, **options) for r in rates), key=lambda t: t[1])[0]


@torch.no_grad()
def predict(net, b):
    net.eval()
    return torch.cat([net(b[i]) for i in torch.arange(len(b)).split(512)])
