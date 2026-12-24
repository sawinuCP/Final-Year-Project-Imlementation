"""Hourly windows together with what was known when the target sensor was last trusted.

Every sensor keeps its readings from ``age`` days before the forecast time: a 96-hour window at the
same hours of the day, and an average over the seven trusted days that end with it. Only past rows
are used. The last sensor is the target.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch

from src.repair_v4.data import PERIODS, STATIONS

AIR = "data/raw/beijing/PRSA_Data_{}_20130301-20170228.csv"              # UCI dataset 501, CC BY 4.0
AIR_SENSORS = ["PM2.5", "NO2", "CO", "PRES", "DEWP", "TEMP", "O3"]       # ozone is the target
POLLUTANTS = [0, 1, 2, 6]                                                # skewed, so modelled as square roots
AIR_PERIODS = {"train": (0, 17544), "val": (17544, 21912), "test": (21912, 26304), "final": (26304, 35064)}

LOOKBACK, HORIZON, TRUSTED = 96, 96, 168                  # hours
AGES = (7, 90)                                            # days since the last trusted reading, in training
FIRST = 24 * AGES[0] + TRUSTED - LOOKBACK


@dataclass
class Batch:
    now: torch.Tensor                                     # [n, 96, sensors]
    trusted: torch.Tensor                                 # [n, 168, sensors]
    age: torch.Tensor                                     # [n], days
    truth: torch.Tensor                                   # [n], true average target level now; for training only
    future: torch.Tensor                                  # [n, 96], target only; for training and scoring only
    real: torch.Tensor                                    # [n, 96], true where the future target was measured

    def __len__(self):
        return len(self.now)

    def __getitem__(self, i):
        return Batch(*(getattr(self, k)[i] for k in self.__dataclass_fields__))

    @property
    def old(self):
        return self.trusted[:, -LOOKBACK:]

    @property
    def ref(self):
        return self.trusted.mean(1)

    def replace(self, **parts):
        return replace(self, **parts)


def is_air(station):
    return station not in STATIONS


def periods(station):
    return AIR_PERIODS if is_air(station) else PERIODS


def series(station):
    """Hourly readings in training standard deviations, and whether each target hour was measured."""
    if is_air(station):
        raw = pd.read_csv(AIR.format(station))[AIR_SENSORS]
        real = raw[AIR_SENSORS[-1]].notna().to_numpy()
        raw = raw.ffill().bfill().to_numpy(np.float32)                         # a gap repeats the last reading
        raw[:, POLLUTANTS] = np.sqrt(raw[:, POLLUTANTS])
    else:
        path, step = STATIONS[station]
        raw = pd.read_csv(path).iloc[::step, 1:].to_numpy(np.float32)
        real = np.ones(len(raw), bool)
    train = raw[slice(*periods(station)["train"])]
    std = train.std(0)
    return torch.tensor((raw - train.mean(0)) / np.where(std == 0, 1, std)), torch.tensor(real)


def windows(data, real, start, stop, stride=1, age=None, rng=None):
    """``age`` in days, or None to draw one per window from ``AGES``."""
    starts = torch.arange(max(start, FIRST), min(stop, len(data)) - LOOKBACK - HORIZON + 1, stride)
    if age is None:
        oldest = ((starts - TRUSTED + LOOKBACK) // 24).clamp(max=AGES[1])      # early windows cannot have an older memory
        ages = AGES[0] + (torch.rand(len(starts), generator=rng) * (oldest - AGES[0] + 1)).long()
    else:
        ages = torch.full((len(starts),), age)
    end = starts + LOOKBACK - 24 * ages                                        # first row after the trusted readings
    if (end > starts).any() or end.min() < TRUSTED:
        raise ValueError("the trusted readings must exist and end before the window starts")
    now = data[starts[:, None] + torch.arange(LOOKBACK)]
    return Batch(now, data[end[:, None] - TRUSTED + torch.arange(TRUSTED)], ages.float(), now[..., -1].mean(1),
                 data[starts[:, None] + LOOKBACK + torch.arange(HORIZON), -1],
                 real[starts[:, None] + LOOKBACK + torch.arange(HORIZON)])


def load(station, period, stride=1, age=None, rng=None):
    return windows(*series(station), *periods(station)[period], stride, age, rng)
