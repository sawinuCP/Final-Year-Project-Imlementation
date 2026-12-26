"""LatentTSF: an autoencoder is trained first and frozen; the forecaster then predicts its hidden states.

Paper: arXiv 2602.00297. Code: github.com/Muyiiiii/LatentTSF (MIT, (c) 2026 Jie Yang). This is a rebuild that
follows the authors' ETTh1 settings: autoencoder 7-64-32-64-7 trained on absolute error, forecasters with 32
channels, loss 10 x squared error + 15 x (1 - cosine) in the hidden space, nothing measured on real values.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn

HORIZON, SENSORS, HIDDEN = 96, 7, 32


class AutoEncoder(nn.Module):
    """Works on each hour separately."""

    def __init__(self, sensors=SENSORS, hidden=HIDDEN, wide=64):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(sensors, wide), nn.ReLU(), nn.Linear(wide, hidden), nn.ReLU())
        self.decode = nn.Sequential(nn.Linear(hidden, wide), nn.ReLU(), nn.Linear(wide, sensors))

    def forward(self, x):
        return self.decode(self.encode(x))


class DLinear(nn.Module):
    """One pair of linear maps over time, shared by all channels."""

    def __init__(self, hours, channels, marks=0):
        super().__init__()
        self.slow, self.fast = nn.Linear(hours, HORIZON), nn.Linear(hours, HORIZON)
        for layer in (self.slow, self.fast):
            nn.init.constant_(layer.weight, 1 / hours)

    def forward(self, x, marks=None):
        x = x.transpose(1, 2)
        pad = torch.cat([x[..., :1].expand(-1, -1, 12), x, x[..., -1:].expand(-1, -1, 12)], -1)
        slow = nn.functional.avg_pool1d(pad, 25, 1)
        return (self.slow(slow) + self.fast(x - slow)).transpose(1, 2)


def encoder(d=32, wide=64, heads=4, layers=2, dropout=0.1):
    layer = nn.TransformerEncoderLayer(d, heads, wide, dropout, "gelu", batch_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class Normalised(nn.Module):
    """Each channel is scaled by its own mean and spread before the network and scaled back afterwards."""

    def forward(self, x, marks=None):
        mean, size = x.mean(1, keepdim=True), (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        return self.body((x - mean) / size, marks) * size + mean


class ITransformer(Normalised):
    def __init__(self, hours, channels, marks=0, d=32):
        super().__init__()
        self.embed, self.drop, self.net = nn.Linear(hours, d), nn.Dropout(0.1), encoder(d)
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, HORIZON)

    def body(self, x, marks):
        tokens = x if marks is None else torch.cat([x, marks], 2)
        z = self.norm(self.net(self.drop(self.embed(tokens.transpose(1, 2)))))
        return self.head(z).transpose(1, 2)[..., :x.shape[2]]


class PatchTST(Normalised):
    """The authors use patches of 120 hours every 60 for a 720-hour history. Short histories need smaller ones."""

    def __init__(self, hours, channels, marks=0, d=32):
        super().__init__()
        self.patch, self.stride = (120, 60) if hours >= 720 else (16, 8)
        n = (hours - self.patch) // self.stride + 2
        self.embed, self.drop, self.net = nn.Linear(self.patch, d, bias=False), nn.Dropout(0.1), encoder(d)
        self.norm, self.head = nn.BatchNorm1d(d), nn.Linear(n * d, HORIZON)
        at, rate = torch.arange(n)[:, None], torch.exp(torch.arange(0, d, 2) * -(math.log(10000.0) / d))
        self.register_buffer("place", torch.stack([torch.sin(at * rate), torch.cos(at * rate)], 2).flatten(1))

    def body(self, x, marks):
        x = x.transpose(1, 2)
        p = torch.cat([x, x[..., -1:].expand(-1, -1, self.stride)], -1).unfold(-1, self.patch, self.stride)
        z = self.net(self.drop(self.embed(p.flatten(0, 1)) + self.place))
        z = self.norm(z.transpose(1, 2))                                                  # [windows x channels, d, patches]
        return self.drop(self.head(z.flatten(1))).view(len(x), x.shape[1], HORIZON).transpose(1, 2)


KINDS = {"DLinear": DLinear, "PatchTST": PatchTST, "iTransformer": ITransformer}


class Plain(nn.Module):
    """The same forecaster on the real readings: "Original" in the paper."""

    def __init__(self, kind, hours, marks=0):
        super().__init__()
        self.net = KINDS[kind](hours, SENSORS, marks)

    def forward(self, x, marks=None, known=None):
        return self.net(x, marks)

    def loss(self, x, y, marks=None, known=None):
        return (self(x, marks) - y).square().mean()


class LatentTSF(nn.Module):
    """``known`` (sensor levels of the trusted week and its age) is our addition; None gives the published model."""

    def __init__(self, kind, hours, coder, marks=0, known=0):
        super().__init__()
        self.coder = copy.deepcopy(coder).requires_grad_(False)
        self.net = KINDS[kind](hours, HIDDEN, marks)
        self.known = nn.Linear(known, HIDDEN) if known else None
        if known:
            nn.init.zeros_(self.known.weight), nn.init.zeros_(self.known.bias)

    def hidden(self, x, marks, known):
        z = self.net(self.coder.encode(x), marks)
        return z if self.known is None else z + self.known(known)[:, None]

    def forward(self, x, marks=None, known=None):
        return self.coder.decode(self.hidden(x, marks, known))

    def loss(self, x, y, marks=None, known=None):
        z, goal = self.hidden(x, marks, known), self.coder.encode(y)
        return 10 * (z - goal).square().mean() + 15 * (1 - nn.functional.cosine_similarity(z, goal, dim=-1).mean())


def train_coder(rows, check, rng, batch=768, rate=5e-4, epochs=500, patience=20, steps=270):
    """``rows`` and ``check`` are [hours, sensors]. One epoch is 270 batches of 32 x 24 hours, as for ETTh1 in the authors' code."""
    coder = AutoEncoder()
    opt, best, keep, wait = torch.optim.Adam(coder.parameters(), lr=rate), float("inf"), None, 0
    for epoch in range(epochs):
        for i in torch.randint(len(rows), (steps, batch), generator=rng):
            loss = (coder(rows[i]) - rows[i]).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            score = (coder(check) - check).abs().mean().item()
        if score < best:
            best, keep, wait = score, copy.deepcopy(coder.state_dict()), 0
        elif (wait := wait + 1) >= patience:
            break
    coder.load_state_dict(keep)
    return coder.eval(), best, epoch + 1


def fit(net, get, n, score, rng, rate=3e-4, batch=256, epochs=100, patience=5):
    """``get(i)`` returns (x, y, marks, known) for training windows ``i``; ``score(net)`` is the validation error."""
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=rate)
    best, keep, wait = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        net.train()
        for i in torch.randperm(n, generator=rng).split(batch):
            loss = net.loss(*get(i))
            opt.zero_grad(); loss.backward(); opt.step()
        now = score(net)
        if now < best:
            best, keep, wait = now, copy.deepcopy(net.state_dict()), 0
        elif (wait := wait + 1) >= patience:
            break
        for group in opt.param_groups:
            group["lr"] = rate / 2 * (1 + math.cos(epoch / epochs * math.pi))
    net.load_state_dict(keep)
    return net.eval(), best, epoch
