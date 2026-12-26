"""CausalTSF-Repair v7: networks that correct a safe forecast, trusted only as far as an honest check allows.

Version 6 added seven networks and failed because it expected far too small errors from them: they got the level
of the target wrong when the trusted week was old. Version 7 keeps version 5's readers and finder and version 6's
risk weighting, and changes three things:

1. A network never forecasts the level itself. It starts from the safest reader (the trusted week alone if the
   target sensor is lost, otherwise the target sensor alone) and learns only a correction. It does not see
   absolute levels or the age of the trusted week, so it cannot memorise "this level means this season".
2. The errors used for the weights are measured on blocks of months after removing every training window that
   shares any hour with the block, including through its trusted week.
3. If a sensor is probably broken, the forecast moves part of the way to the plain average of version 5 and the
   networks (``MIX``; 0 switches this off).
"""

from __future__ import annotations

import torch
from torch import nn

from src.repair_v5 import system as v5
from src.repair_v5.data import HORIZON, LOOKBACK, TRUSTED
from src.repair_v5.forecasters import ITransformer
from src.repair_v6.system import AGE_EDGES, CAUTION, FORBIDDEN, PRIOR, Pool, average, lowest_error, unaffected

MIX = 0.5
SPAN = LOOKBACK + HORIZON


class Correction(nn.Module):
    """iTransformer on the changes since the trusted week. Its output is added to the forecast of ``safe``."""

    def __init__(self, safe):
        super().__init__()
        self.safe, self.net = safe, ITransformer(14, HORIZON, 0)
        nn.init.zeros_(self.net.head.weight), nn.init.zeros_(self.net.head.bias)      # starts as the safe forecast

    def forward(self, b):
        ref = b.ref[:, None]
        x = torch.cat([(b.now - ref)[..., :-1], b.old - ref, (b.now - ref)[..., -1:]], 2)
        return self.safe(b) + self.net(x.transpose(1, 2), b.ref[:, :0])


def train_network(clean, seen, see, working, rng, hide=0.3, epochs=14, rate=5e-4, batch=64):
    """Trained with random sensors hidden, never on simulated faults. The target sensor is never hidden."""
    sensors = clean.now.shape[2]
    net = Correction(v5.VirtualTarget(seen, list(range(sensors if working < sensors else sensors - 1))))
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        net.train()
        x = see(clean, rng)
        for i in torch.randperm(len(x), generator=rng).split(batch):
            b = x[i]
            keep = (torch.rand(len(b), 1, sensors, generator=rng) >= hide) / (1 - hide)
            keep[..., -1] = 1
            ref = b.ref[:, None]
            loss = (net(b.replace(now=(b.now - ref) * keep + ref)) - clean.future[i]).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        schedule.step()
    return net.eval()


def separate(age, step, block):
    """Training windows that share no hour with the windows in ``block``: not in their readings, future or trusted week."""
    start = torch.arange(len(age)) * step
    first, last = start[block[0]], start[block[-1]] + SPAN
    trusted_end = start + LOOKBACK - 24 * age.long()
    clear = ((start + SPAN <= first) | (start >= last)) & ((trusted_end <= first) | (trusted_end - TRUSTED >= last))
    return clear.nonzero()[:, 0]


class RepairSystem:
    """``clean`` holds training windows ``step`` hours apart, ``early`` a short later period to calibrate the finder."""

    def __init__(self, clean, early, see, working, rng, step=2, folds=(6, 18), mix=None, base=None):
        self.v5 = base or v5.RepairSystem(clean, early, see, working, rng, level=0.0)      # ``base``: a trained version 5 to share
        if base is None:
            self.v5.finder.calibrate(see(early, rng))                      # only for the warning light, not for the forecast
        self.working, self.good, self.mix = working, unaffected(working), MIX if mix is None else mix
        seen = see(clean, rng)
        self.relations = v5.v4_finder.Relations(seen.now - seen.ref[:, None]), v5.v4_finder.Relations(seen.now)
        self.pool = Pool(seen, working)
        self.networks = [train_network(clean, seen, see, working, rng)]
        self.errors = self._joint_errors(clean, seen, see, rng, step, *folds)
        blocked = FORBIDDEN * torch.diag_embed((~self.good).float())[None]
        both = self.good[:, :, None] & self.good[:, None, :]
        self.usual = torch.where(both[None], self.errors, self.errors[:, :1])
        self.plan = lowest_error((self.usual + blocked).flatten(0, 1), 1500).view(self.errors.shape[:3])

    def _joint_errors(self, clean, seen, see, rng, step, net_folds, reader_folds):
        """[age, case, forecast, forecast]: average product of errors on months that share nothing with the fit."""
        at = torch.arange(len(clean))
        blocks, fine = at.chunk(net_folds), at.chunk(reader_folds)
        nets = []
        for h in blocks:
            rest = separate(clean.age, step, h)
            nets.append(train_network(clean[rest], seen[rest], see, self.working, rng))
        self.networks += nets                                              # all seven are used later
        pools = [Pool(seen[separate(clean.age, step, h)], self.working) for h in fine]
        group, out = self._age(clean), []
        for k in range(self.working + 1):
            x = see(clean, rng)
            if k:
                x = v5.damage(x, torch.full((len(x),), k - 1), self.relations, rng)
            with torch.no_grad():
                f = torch.cat([torch.cat([p(x[h])[0] for p, h in zip(pools, fine)]),
                               torch.cat([average([m], x[h]) for m, h in zip(nets, blocks)])[:, None]], 1)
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
        weighted, plain = (w[..., None] * f).sum(1), (old["soft"] + f[:, -1]) / 2
        part = self.mix * (1 - p[:, :1])
        return {"v7": (1 - part) * weighted + part * plain, "weighted": weighted, "average": plain, "v5": old["soft"], "before": old["before"],
                "network": f[:, -1], "options": f, "weights": w, "probabilities": p}
