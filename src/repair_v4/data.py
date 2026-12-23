"""Hourly windows from any ETT file, by row range, scaled on the training year only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

LOOKBACK = HORIZON = 96
STATIONS = {"station1": ("data/raw/ETTh1.csv", 1), "station2": ("data/raw/ETTm2.csv", 4)}
# Hourly rows. "later" lies after the standard ETT benchmark period.
PERIODS = {"train": (0, 8640), "val": (8640, 11520), "test": (11520, 14400), "later": (14400, 17420)}


def load_windows(station: str, period: str, stride: int = 1):
    """Every window stays wholly inside its period, so periods never share a row."""
    path, step = STATIONS[station]
    raw = pd.read_csv(path).iloc[::step, 1:].to_numpy(np.float32)
    train = raw[slice(*PERIODS["train"])]
    std = train.std(0)
    data = (raw - train.mean(0)) / np.where(std == 0, 1, std)
    a, b = PERIODS[period]
    starts = np.arange(a, min(b, len(data)) - LOOKBACK - HORIZON + 1, stride)
    x = np.stack([data[i:i + LOOKBACK] for i in starts])
    y = np.stack([data[i + LOOKBACK:i + LOOKBACK + HORIZON] for i in starts])
    return torch.from_numpy(x).float(), torch.from_numpy(y).float()
