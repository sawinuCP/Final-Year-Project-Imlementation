"""Weigh forecasts by risk: the lowest expected squared error, given how likely each sensor is broken.

For every case "nothing is wrong" or "sensor k is broken", training windows that the readers never saw
give the matrix of joint forecast errors of all readers. At run time the matrices are mixed with the
finder's probabilities, and the weights minimise the mixed error. A forecast that could be very wrong
gets little weight even when its sensor is probably fine.
"""

from __future__ import annotations

import torch

from src.repair_v5.system import damage

from .system import GAP, Pool

AGE_EDGES = (30.0, 60.0)


def bins(age):
    return torch.bucketize(age, torch.tensor(AGE_EDGES))


class Risk:
    def __init__(self, clean, see, working, relations, rng, folds=6, repeats=3, step=2):
        at, total, count = torch.arange(len(clean)), None, None
        self.working = working
        for h in at.chunk(folds):
            rest = at[(at < h[0] - GAP // step) | (at > h[-1] + GAP // step)]
            pool, c = Pool(see(clean[rest], rng), working), clean[h]
            if total is None:
                total, count = torch.zeros(3, working + 1, len(pool), len(pool)), torch.zeros(3, working + 1)
            for k in range(working + 1):
                for _ in range(repeats if k else 1):
                    x = see(c, rng)
                    if k:
                        x = damage(x, torch.full((len(c),), k - 1), relations, rng)
                    e = pool(x)[0] - c.future[:, None]
                    each = e @ e.transpose(1, 2) / e.shape[2]
                    for a in range(3):
                        pick = bins(c.age) == a
                        total[a, k] += each[pick].sum(0)
                        count[a, k] += pick.sum()
        self.matrix = total / count[..., None, None]

    def weights(self, p, age, steps=400):
        """Weights that are not negative and sum to one, by exponentiated gradient."""
        m = (p[..., None, None] * self.matrix[bins(age)]).sum(1)
        m = m / m.diagonal(dim1=1, dim2=2).amin(1)[:, None, None]
        w = torch.full(m.shape[:2], 1 / m.shape[1])
        rate = 1 / m.diagonal(dim1=1, dim2=2).amax(1, keepdim=True).clamp(max=20)
        for _ in range(steps):
            g = (m @ w[..., None])[..., 0]
            w = (w.log() - rate * (g - (w * g).sum(1, keepdim=True))).softmax(1).clamp_min(1e-9)
        return w / w.sum(1, keepdim=True)
