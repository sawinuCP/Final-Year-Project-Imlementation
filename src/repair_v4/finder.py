"""Stage 2 of v4: a small learned fault finder.

It is trained only on normal history that we damage ourselves, one random
sensor at a time. It returns a probability for "nothing is wrong" and one for
each sensor. It is never told which sensor carries the shortcut.
"""

from __future__ import annotations

import math

import torch

KINDS = ("relation", "reversed", "link_lost", "other_window", "other_residual", "wave", "stuck", "drift", "noise", "spike")


class Relations:
    """Linear estimate of each sensor from the others at the same hour.

    ``weight[0]`` uses all other sensors. ``weight[q + 1]`` also leaves out sensor q,
    so damage can break the part of a sensor that only one neighbour explains.
    """

    def __init__(self, x, ridge=1e-2):
        flat = x.flatten(0, 1)
        self.mean = flat.mean(0)
        z = flat - self.mean
        cov = z.T @ z / len(z)
        d = cov.shape[0]
        self.weight = torch.zeros(d + 1, d, d)
        for q in range(-1, d):
            for j in range(d):
                rest = [k for k in range(d) if k not in (j, q)]
                self.weight[q + 1, rest, j] = torch.linalg.solve(cov[rest][:, rest] + ridge * torch.eye(len(rest)), cov[rest, j])

    def estimate(self, x):
        return (x - self.mean) @ self.weight[0] + self.mean

    def estimate_one(self, x, sensor, left_out):
        """Estimate ``sensor`` in each window; ``left_out`` is 0 for none, else sensor index + 1."""
        w = self.weight[left_out, :, sensor]                                     # [N, sensors]
        return ((x - self.mean) * w[:, None]).sum(-1) + self.mean[sensor][:, None]


def damage(x, sensor, relations, rng, kinds=KINDS):
    """Break one sensor per window with random kind and random size."""
    n, length, _ = x.shape
    i = torch.arange(n)
    left_out = torch.randint(x.shape[2] + 1, (n,), generator=rng)
    s, est = x[i, :, sensor], relations.estimate_one(x, sensor, left_out)
    other = torch.randperm(n, generator=rng)
    s2, est2 = x[other, :, sensor], relations.estimate_one(x[other], sensor, left_out)

    def u(a, b):
        return a + (b - a) * torch.rand(n, 1, generator=rng)

    sign = (torch.rand(n, 1, generator=rng) < 0.5).float() * 2 - 1
    t = torch.arange(length).float()[None]
    spikes = (torch.rand(n, length, generator=rng) < 0.03).float()
    spikes[i, torch.randint(length, (n,), generator=rng)] = 1
    options = {
        "relation": est + u(-1.5, 0.4) * (s - est),
        "reversed": est - u(0.8, 1.2) * (s - est),
        "link_lost": est + u(-0.1, 0.1) * (s - est),
        "other_window": s2,
        "other_residual": est + s2 - est2,
        "wave": s + u(0.3, 2.0) * torch.sin(2 * math.pi * torch.exp(u(math.log(1 / 96), math.log(0.45))) * t + u(0, 6.283)),
        "stuck": s[:, :1].expand(-1, length) if length else s,
        "offset": s + sign * u(0.5, 2.5),
        "drift": s + sign * u(0.8, 3.0) * t / length,
        "noise": s + u(0.3, 1.5) * torch.randn(n, length, generator=rng),
        "spike": s + sign * u(2, 6) * spikes,
    }
    pick = torch.randint(len(kinds), (n,), generator=rng)
    out = x.clone()
    out[i, :, sensor] = torch.stack([options[k] for k in kinds])[pick, i]
    return out

