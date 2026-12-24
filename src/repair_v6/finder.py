"""v5's finder with one more kind of evidence: how far the forecasts of the readers lie apart.

If sensor k is broken, the readers that ignore k, the trusted week and the target sensor still agree with
each other, while every reader that uses k moves away. The readers used in training never saw the windows
they are applied to.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.repair_v4 import finder as v4_finder
from src.repair_v4.system import BandAgreement
from src.repair_v5.system import Finder, damage, growth, usual

from .system import GAP, Gate, GateNet, Pool


class LevelFinder(Gate):
    def __init__(self, clean, early, see, working, rng, members=5, epochs=15, folds=12, step=2):
        at = torch.arange(len(clean))
        seen = see(clean, rng)
        self.working = working
        self.relations = v4_finder.Relations(seen.now - seen.ref[:, None]), v4_finder.Relations(seen.now)
        normal = Finder._view(seen)
        self.agreement, self.all, self.spread = BandAgreement(normal), v4_finder.Relations(normal), growth(seen)
        parts = []
        for h in at.chunk(folds):
            rest = at[(at < h[0] - GAP // step) | (at > h[-1] + GAP // step)]
            parts.append((h, BandAgreement(normal[rest]), Pool(seen[rest], working)))
        self.pool, self.temperature = Pool(seen, working), 1.0

        def fresh(c):
            x, sensor = see(c, rng), torch.randint(working, (len(c),), generator=rng)
            bad = torch.rand(len(c), generator=rng) < 0.6
            broken = damage(x, sensor, self.relations, rng)
            return x.replace(now=torch.where(bad[:, None, None], broken.now, x.now)), torch.where(bad, sensor + 1, 0)

        def draw():
            rows = []
            for h, agreement, pool in parts:
                x, t = fresh(clean[h])
                rows.append((*self._inputs(x, pool.levels(x), agreement), t))
            return [torch.cat(v) for v in zip(*rows)]

        first = draw()
        self.norm = [(v.mean(0), v.std(0) + 1e-3) for v in first[:3]]
        readers = first[2].shape[1] // 3
        self.nets = []
        for _ in range(members):
            net = GateNet(first[0].shape[2], 6 * first[0].shape[3], first[1].shape[1], working, readers)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=5e-2)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            for _ in range(epochs):
                *inputs, t = draw()
                inputs = self._scale(inputs)
                net.train()
                for i in torch.randperm(len(t), generator=rng).split(128):
                    loss = F.cross_entropy(net(*[v[i] for v in inputs])[:, :working + 1], t[i])
                    opt.zero_grad(); loss.backward(); opt.step()
                schedule.step()
            self.nets.append(net.eval())
        checks = [fresh(early) for _ in range(3)]
        raw, truth = torch.cat([self.probabilities(x) for x, _ in checks]).log(), torch.cat([t for _, t in checks])
        self.temperature = min((0.7, 1.0, 1.4, 2.0, 2.8, 4.0), key=lambda v: F.cross_entropy(raw / v, truth).item())

    @torch.no_grad()
    def probabilities(self, b):
        x = self._scale(self._inputs(b, self.pool.levels(b), self.agreement))
        p = torch.stack([net(*x)[:, :self.working + 1].softmax(1) for net in self.nets]).mean(0).clamp_min(1e-9)
        return (p.log() / self.temperature).softmax(1).clamp_min(1e-12)
