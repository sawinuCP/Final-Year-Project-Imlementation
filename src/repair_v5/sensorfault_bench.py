"""The eight scored faults of SensorFault-Bench (arXiv 2605.10822), rewritten from its Apache-2.0 code.

Each window draws a severity s from [0, 1]. Up to four of the seven sensors break together, the target
included. Sizes are in training standard deviations. Only the current window changes.
"""

from __future__ import annotations

import math

import numpy as np
import torch

FAULTS = ("drift", "attenuation", "noise", "stuck_sensor", "missing_data", "spike", "time_stretch", "time_compress")


def _int(low, high, rng):
    return int(torch.randint(low, high, (1,), generator=rng))


def fault(x, kind, s, rng):
    """One window [hours, sensors]."""
    n, c = x.shape
    x, clean = x.clone(), x
    if s == 0:
        return x
    if kind == "missing_data":
        gap = math.ceil(s * 0.5 * (n - 1))
        a = _int(1, n - gap + 1, rng)
        x[a:a + gap] = x[a - 1].clone()
        return x
    most = math.ceil(0.5 * c)
    hit = torch.randperm(c, generator=rng)[:1 + int(s * (most - 1))]
    if kind == "drift":
        x[:, hit] += 0.75 * s
    elif kind == "attenuation":
        x[:, hit] *= 1 - 0.75 * s
    elif kind == "noise":
        x[:, hit] += s * torch.randn(n, len(hit), generator=rng)
    elif kind == "spike":
        for k in hit:
            x[_int(1, n, rng), k] += 7.5 * s
    elif kind == "stuck_sensor":
        long = math.ceil(s * (n - 1))
        for k in hit:
            a = _int(1, n - long + 1, rng)
            x[a:a + long, k] = clean[a - 1, k]
    elif kind in ("time_stretch", "time_compress"):
        speed = 1 / (1 + 4 * s if kind == "time_stretch" else 1 - 0.9 * s)
        half = math.ceil(n / 2)
        a = _int(1, n - half + 1, rng)
        at = np.cumsum(np.full(half, speed)) + a - 1
        for k in hit:
            x[a:a + half, k] = torch.from_numpy(np.interp(at, np.arange(n), clean[:, k].numpy())).float()
        # In the original, stretching also holds the last value past the window; that never triggers for speed <= 1.
    else:
        raise ValueError(kind)
    return x


def broken(b, kind, rng):
    sizes = torch.rand(len(b), generator=rng).tolist()
    return b.replace(now=torch.stack([fault(x, kind, s, rng) for x, s in zip(b.now, sizes)]))
