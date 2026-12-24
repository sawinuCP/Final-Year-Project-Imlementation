"""CausalTSF-Repair v6: a pool of forecasts with safe fallbacks, and a gate trained on forecast error.

v5 asked "which sensor is broken?" and could only leave out one sensor. v6 asks "which forecast will be
most accurate?" and adds two forecasts that need no other sensor: the trusted week alone, and the target
sensor alone. The gate learns the weights from damaged training windows, with forecasts made by readers
that never saw those windows.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.repair_v4 import finder as v4_finder
from src.repair_v4.finder import damage as break_one
from src.repair_v4.system import BANDS, FINDER_KINDS, BandAgreement, Scorer
from src.repair_v5.system import Finder, VirtualTarget, damage, growth, usual

GAP = 192                                                 # hours between windows used to fit and to practise on


class Pool:
    """Every sensor, every sensor but one, the trusted week alone, and (if it works) the target alone."""

    def __init__(self, seen, working):
        c = seen.now.shape[2]
        lost = [] if working == c else [c - 1]
        hidden = [lost] + [lost + [k] for k in range(working)] + [list(range(c))]
        if not lost:
            hidden.append(list(range(c - 1)))
        self.readers = [VirtualTarget(seen, h) for h in hidden]

    def __len__(self):
        return len(self.readers)

    def levels(self, b):
        return torch.stack([r.level(b) for r in self.readers], 1)

    def __call__(self, b):
        """Forecasts [n, readers, hours] and target levels [n, readers]."""
        return torch.stack([r(b) for r in self.readers], 1), self.levels(b)


def wear(b, working, relations, rng, most=4):
    """Partial damage to one to four sensors at once. Severity is uniform, so most cases are mild."""
    ref, x = b.ref[:, None], b.now
    count = torch.randint(1, most + 1, (len(b),), generator=rng)
    order = torch.rand(len(b), working, generator=rng).argsort(1)
    for j in range(most):
        broken = break_one(b.now - ref, order[:, j], relations[0], rng, FINDER_KINDS) + ref
        size = torch.rand(len(b), 1, 1, generator=rng) * (j < count)[:, None, None]
        x = x + size * (broken - b.now)
    return b.replace(now=x)


class GateNet(nn.Module):
    def __init__(self, channels, bands, slow, working, readers):
        super().__init__()
        self.working, self.base = working, Scorer(channels)
        self.shared = nn.Sequential(nn.Linear(bands + 8, 96), nn.GELU(), nn.Dropout(0.3), nn.Linear(96, 48), nn.GELU())
        self.name, self.blame = nn.Parameter(torch.zeros(channels, 8)), nn.Linear(48, 1)
        self.rest = nn.Sequential(nn.Dropout(0.2), nn.Linear(slow + 48 + 3 * readers, 128), nn.GELU(), nn.Dropout(0.4),
                                  nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, readers))

    def forward(self, bands, slow, moves):
        v = self.shared(torch.cat([self.base.compare(bands), self.name[None].expand(len(bands), -1, -1)], -1))
        out = self.rest(torch.cat([slow, v.mean(1), moves], 1))
        blame = self.blame(v)[:, :self.working, 0]
        return out + torch.cat([out.new_zeros(len(out), 1), blame, out.new_zeros(len(out), out.shape[1] - 1 - self.working)], 1)


class Gate:
    """Average of several gate networks. Uses v5's views of the data."""

    def __init__(self, clean, see, working, rng, members=5, epochs=15, folds=6, objective="relative", mix=(0.35, 0.45, 0.2)):
        n, at = len(clean), torch.arange(len(clean))
        seen = see(clean, rng)
        self.relations = v4_finder.Relations(seen.now - seen.ref[:, None]), v4_finder.Relations(seen.now)
        normal = Finder._view(seen)
        self.agreement, self.all, self.spread = BandAgreement(normal), v4_finder.Relations(normal), growth(seen)
        held = [h for h in at.chunk(folds)]
        step = 2                                          # windows are two hours apart in training
        parts = []
        for h in held:
            rest = at[(at < h[0] - GAP // step) | (at > h[-1] + GAP // step)]
            parts.append((h, BandAgreement(normal[rest]), Pool(seen[rest], working)))

        def fresh(c):
            x, u = see(c, rng), torch.rand(len(c), 1, 1, generator=rng)
            one = damage(x, torch.randint(working, (len(c),), generator=rng), self.relations, rng)
            many = wear(x, working, self.relations, rng)
            return x.replace(now=torch.where(u < mix[0], x.now, torch.where(u < mix[0] + mix[1], one.now, many.now)))

        def draw():
            rows = []
            for h, agreement, pool in parts:
                x = fresh(clean[h])
                f, level = pool(x)
                rows.append((*self._inputs(x, level, agreement), f, clean.future[h]))
            return [torch.cat(v) for v in zip(*rows)]

        first = draw()
        self.norm = [(v.mean(0), v.std(0) + 1e-3) for v in first[:3]]
        readers = first[3].shape[1]
        self.nets = []
        for _ in range(members):
            net = GateNet(first[0].shape[2], 6 * first[0].shape[3], first[1].shape[1], working, readers)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=5e-2)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            for _ in range(epochs):
                *inputs, f, y = draw()
                inputs = self._scale(inputs)
                each = (f - y[:, None]).square().mean(2)
                scale = 0.05 + each.median(1).values if objective == "relative" else torch.ones(len(y))
                net.train()
                for i in torch.randperm(len(y), generator=rng).split(128):
                    w = net(*[v[i] for v in inputs]).softmax(1)
                    loss = (((w[..., None] * f[i]).sum(1) - y[i]).square().mean(1) / scale[i]).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                schedule.step()
            self.nets.append(net.eval())

    def _inputs(self, b, level, agreement):
        now, before = agreement(Finder._view(b)), agreement(Finder._view(Finder._trusted(b)))
        slow = []
        for x in (Finder._view(b), Finder._view(Finder._trusted(b))):
            z = torch.fft.rfft(torch.cat([x, x - self.all.estimate(x)], -1), dim=1)[:, :13] / 10
            slow += [z.real.flatten(1), z.imag.flatten(1)]
        width = usual(self.spread, b.age).sqrt()[:, None]
        move = (level - b.ref[:, -1:]) / width            # how large a change each reader claims, for this age
        apart = level - level.median(1, keepdim=True).values
        seen = level - b.now[..., -1].median(1, keepdim=True).values
        return torch.cat([now, now - before], 3), torch.cat([*slow, b.ref[:, -1:], b.age[:, None] / 90], 1), torch.cat([move, apart, seen], 1)

    def _scale(self, inputs):
        return [((v - m) / s).clamp(-6, 6) for v, (m, s) in zip(inputs, self.norm)]

    @torch.no_grad()
    def __call__(self, b, level):
        x = self._scale(self._inputs(b, level, self.agreement))
        return torch.stack([net(*x).softmax(1) for net in self.nets]).mean(0)


class RepairSystem:
    def __init__(self, clean, see, working, rng, **options):
        self.pool = Pool(see(clean, rng), working)
        self.gate = Gate(clean, see, working, rng, **options)

    @torch.no_grad()
    def __call__(self, b):
        f, level = self.pool(b)
        w = self.gate(b, level)
        return {"before": f[:, 0], "soft": (w[..., None] * f).sum(1), "options": f, "weights": w}
