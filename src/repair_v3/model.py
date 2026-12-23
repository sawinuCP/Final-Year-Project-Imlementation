"""Stage 1 state encoder and Stage 2 PatchTST-style forecaster."""

from __future__ import annotations

import torch
import torch.nn as nn


def _layer(d, heads, dropout):
    return nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True, activation="gelu")


class StateForecaster(nn.Module):
    """Patches -> bottleneck state per sensor -> forecast.

    ``hidden`` is a [batch, sensors] bool mask. A hidden sensor's readings are
    replaced before any computation, so they cannot influence the forecast.
    """

    def __init__(self, sensors=7, lookback=96, horizon=96, patch=16, stride=8, d=48, d_state=16,
                 heads=4, dropout=0.1, mix_sensors=True):
        super().__init__()
        self.patch, self.stride, self.mix_sensors = patch, stride, mix_sensors
        n = (lookback - patch) // stride + 1
        self.embed = nn.Linear(patch, d)
        self.position = nn.Parameter(0.02 * torch.randn(1, n, d))
        self.sensor = nn.Parameter(0.02 * torch.randn(1, sensors, 1, d))
        self.missing = nn.Parameter(0.02 * torch.randn(1, 1, 1, d))
        self.temporal = _layer(d, heads, dropout)                       # Stage 1
        self.to_state = nn.Linear(d, 2 * d_state)
        self.from_state = nn.Linear(n * d_state, 2 * d)                 # Stage 2
        self.cross = nn.TransformerEncoder(_layer(2 * d, heads, dropout), 2, enable_nested_tensor=False)
        self.head = nn.Linear(2 * d, horizon)
        self.rebuild = nn.Linear(2 * d, lookback)
        nn.init.zeros_(self.head.weight)

    def encode(self, x, hidden=None):
        b, _, c = x.shape
        hidden = torch.zeros(b, c, dtype=torch.bool) if hidden is None else hidden
        x = x.masked_fill(hidden[:, None, :], 0.0)
        tokens = self.embed(x.transpose(1, 2).unfold(-1, self.patch, self.stride))
        tokens = torch.where(hidden[:, :, None, None], self.missing, tokens) + self.sensor + self.position[:, None]
        mean, log_var = self.to_state(self.temporal(tokens.flatten(0, 1))).unflatten(0, (b, c)).chunk(2, -1)
        return mean, log_var.clamp(-8, 4), x, hidden

    def decode(self, state, x, hidden):
        h = self.from_state(state.flatten(2))
        h = self.cross(h, src_key_padding_mask=None) if self.mix_sensors else h
        level = x[:, -24:].mean(1).masked_fill(hidden, 0.0)
        return (level[..., None] + self.head(h)).transpose(1, 2), self.rebuild(h).transpose(1, 2)

    def forward(self, x, hidden=None):
        mean, _, x, hidden = self.encode(x, hidden)
        return self.decode(mean, x, hidden)[0]


def state_loss(mean, log_var):
    return 0.5 * (mean.square() + log_var.exp() - 1 - log_var).mean()
