"""Simple channel-mixing ERM control for the separate-channel cue experiment."""

import torch
from torch import nn


class CrossChannelMLP(nn.Module):
    def __init__(self, seq_len=96, pred_len=96, channels=7, hidden=128):
        super().__init__()
        self.pred_len, self.channels = pred_len, channels
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(seq_len * channels, hidden),
                                     nn.GELU(), nn.Linear(hidden, pred_len * channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).reshape(x.shape[0], self.pred_len, self.channels)
