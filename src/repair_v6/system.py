"""CausalTSF-Repair v6: combine safe forecasts by risk.

v5 asks "which sensor is broken?" and averages forecasts that leave one sensor out. v6 keeps v5's readers
and finder and changes the last step:

1. More forecasts to choose from: the trusted week alone, the target sensor alone (if it works), and the
   average of seven small iTransformers trained with random sensors hidden ("exogenous dropout",
   arXiv 2607.05452). No simulated fault is used to train them.
2. The errors all forecasts make together are measured on training months they were not trained on, once
   for "nothing is wrong" and once for each broken sensor.
3. For every window, the weights minimise the expected squared error, given the finder's probabilities and
   how far each forecast that uses a suspect sensor has moved away from the forecasts that do not.
"""

from __future__ import annotations

import torch

from src.repair_v4 import finder as v4_finder
from src.repair_v4.finder import damage as break_one
from src.repair_v4.system import FINDER_KINDS
from src.repair_v5 import system as v5
from src.repair_v5.forecasters import Informed, predict

GAP = 192                                                 # hours between the windows used to fit and to measure errors
AGE_EDGES = (30.0, 60.0)                                  # errors are measured for three ages of the trusted week
PRIOR = 10.0                                              # faults are rarer in use than in the finder's training
CAUTION = 3.0                                             # weight of the disagreement with the unaffected forecasts
FORBIDDEN = 1e3


class Pool:
    """Every sensor, every sensor but one, the trusted week alone, and (if it works) the target alone."""

    def __init__(self, seen, working):
        c = seen.now.shape[2]
        lost = [] if working == c else [c - 1]
        hidden = [lost] + [lost + [k] for k in range(working)] + [list(range(c))]
        if not lost:
            hidden.append(list(range(c - 1)))
        self.readers = [v5.VirtualTarget(seen, h) for h in hidden]

    def __call__(self, b):
        """Forecasts [n, readers, hours] and target levels [n, readers]."""
        return torch.stack([r(b) for r in self.readers], 1), torch.stack([r.level(b) for r in self.readers], 1)


def unaffected(working):
    """[case, forecast]: which forecasts stay valid when nothing (case 0) or sensor k - 1 (case k) is broken."""
    readers = working + 2 + (working == 7)
    good = torch.zeros(working + 1, readers + 1, dtype=torch.bool)
    good[0], good[:, working + 1], good[:, -1] = True, True, True          # trusted week; the networks learned to work without any one sensor
    good[torch.arange(1, working + 1), torch.arange(1, working + 1)] = True
    if working == 7:
        good[1:7, working + 2] = True                                      # the target alone, unless the target is broken
    return good


def lowest_error(m, steps=300):
    """Weights that are not negative and sum to one and minimise w' m w, by exponentiated gradient."""
    m = m / m.diagonal(dim1=1, dim2=2).amin(1)[:, None, None]
    w = torch.full(m.shape[:2], 1 / m.shape[1])
    rate = 1 / m.diagonal(dim1=1, dim2=2).amax(1, keepdim=True).clamp(max=20)
    for _ in range(steps):
        g = (m @ w[..., None])[..., 0]
        w = (w.log() - rate * (g - (w * g).sum(1, keepdim=True))).softmax(1).clamp_min(1e-9)
    return w / w.sum(1, keepdim=True)


def wear(b, working, relations, rng, most=4):
    """Partial damage to one to four sensors at once. Severity is uniform, so most cases are mild. Development tests only."""
    ref, x = b.ref[:, None], b.now
    count = torch.randint(1, most + 1, (len(b),), generator=rng)
    order = torch.rand(len(b), working, generator=rng).argsort(1)
    for j in range(most):
        broken = break_one(b.now - ref, order[:, j], relations[0], rng, FINDER_KINDS) + ref
        size = torch.rand(len(b), 1, 1, generator=rng) * (j < count)[:, None, None]
        x = x + size * (broken - b.now)
    return b.replace(now=x)


def train_network(clean, see, working, rng, hide=0.3, epochs=14, rate=5e-4, batch=64):
    """iTransformer on version 5's readings. A hidden sensor shows no change since the trusted week, and the others are scaled up."""
    net = Informed("iTransformer")
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        net.train()
        x = see(clean, rng)
        for i in torch.randperm(len(x), generator=rng).split(batch):
            b = x[i]
            keep = (torch.rand(len(b), 1, b.now.shape[2], generator=rng) >= hide) / (1 - hide)
            keep[..., -1] = 1                                              # the target sensor is never hidden
            ref = b.ref[:, None]
            loss = (net(b.replace(now=(b.now - ref) * keep + ref)) - clean.future[i]).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        schedule.step()
    return net.eval()


def left_out(clean, folds, step=2):
    """Blocks of windows and, for each, the training windows at least ``GAP`` hours away from it."""
    at = torch.arange(len(clean))
    return [(h, at[(at < h[0] - GAP // step) | (at > h[-1] + GAP // step)]) for h in at.chunk(folds)]


def average(nets, b):
    return torch.stack([predict(n, b) for n in nets]).mean(0)


class RepairSystem:
    """``clean`` holds training windows two hours apart, ``early`` a short later period to calibrate the finder."""

    def __init__(self, clean, early, see, working, rng, step=2, folds=(6, 20)):
        self.v5 = v5.RepairSystem(clean, early, see, working, rng, level=0.0)
        self.v5.finder.calibrate(see(early, rng))                          # only for the warning light, not for the forecast
        self.working, self.good = working, unaffected(working)
        seen = see(clean, rng)
        self.relations = v4_finder.Relations(seen.now - seen.ref[:, None]), v4_finder.Relations(seen.now)
        self.pool = Pool(seen, working)
        self.networks = [train_network(clean, see, working, rng)]
        self.errors = self._joint_errors(clean, seen, see, rng, step, *folds)
        blocked = FORBIDDEN * torch.diag_embed((~self.good).float())[None]
        self.plan = lowest_error((self.errors + blocked).flatten(0, 1), 3000).view(self.errors.shape[:3])
        both = self.good[:, :, None] & self.good[:, None, :]
        self.usual = torch.where(both[None], self.errors, self.errors[:, :1])

    def _joint_errors(self, clean, seen, see, rng, step, net_folds, reader_folds):
        """[age, case, forecast, forecast]: average product of errors on months left out of the fit."""
        blocks = left_out(clean, net_folds, step)
        nets = [train_network(clean[rest], see, self.working, rng) for _, rest in blocks]
        self.networks += nets                                              # all seven are used later
        pools = [(h, Pool(seen[rest], self.working)) for h, rest in left_out(clean, reader_folds, step)]
        group, out = self._age(clean), []
        for k in range(self.working + 1):
            x = see(clean, rng)
            if k:
                x = v5.damage(x, torch.full((len(x),), k - 1), self.relations, rng)
            with torch.no_grad():
                f = torch.cat([torch.cat([p(x[h])[0] for h, p in pools]), torch.cat([predict(n, x[h]) for n, (h, _) in zip(nets, blocks)])[:, None]], 1)
            e = f - clean.future[:, None]
            joint = e @ e.transpose(1, 2) / e.shape[2]
            out.append(torch.stack([joint[group == a].mean(0) for a in range(len(AGE_EDGES) + 1)]))
        return torch.stack(out, 1)

    @staticmethod
    def _age(b):
        return torch.bucketize(b.age, torch.tensor(AGE_EDGES))

    @torch.no_grad()
    def __call__(self, b):
        old = self.v5(b)
        p = old["probabilities"].clone()
        p[:, 0] *= PRIOR
        p = p / p.sum(1, keepdim=True)
        f, a = torch.cat([self.pool(b)[0], average(self.networks, b)[:, None]], 1), self._age(b)
        safe = torch.einsum("nke,neh->nkh", self.plan[a], f)                 # best forecast from the unaffected ones, per case
        moved = (f[:, None] - safe[:, :, None]) * ~self.good[None, :, :, None]
        risk = torch.einsum("nk,nkeg->neg", p, self.usual[a])
        risk = risk + CAUTION * torch.einsum("nk,nkeh,nkgh->neg", p, moved, moved) / f.shape[2]
        w = lowest_error(risk)
        return {"v6": (w[..., None] * f).sum(1), "v5": old["soft"], "before": old["before"], "network": f[:, -1], "options": f,
                "weights": w, "probabilities": p, "average": (old["soft"] + f[:, -1]) / 2}
