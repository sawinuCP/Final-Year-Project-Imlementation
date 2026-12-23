"""CausalTSF-Repair v4: learned fault finder, "act only when sure" rule, one extra forecast.

Stage 1: a forecaster trained with sensors hidden, on windows whose levels are varied.
Stage 2: a finder that gives a probability to "nothing is wrong" and to each sensor.
Stage 3: hide the suspect and forecast again, but only when the finder is sure enough.
The ordinary forecast is always produced and is kept in every other case.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.repair_v3.guard import hide_one
from src.repair_v3.model import StateForecaster, state_loss

from .finder import KINDS, Relations, damage

EDGES = (0, 1, 2, 4, 5, 8, 9, 12, 16, 25, 36, 49)        # groups of cycles, from the level up to 2-hour cycles
BANDS = len(EDGES) - 1
SLOW = 13                                                # cycles whose timing is also given to the finder
FINDER_KINDS = KINDS + ("reversed",) * 3 + ("link_lost",)
ACT_LIMIT = 0.9                                          # repair only when at least this sure of the suspect


def vary_levels(x, y, rng, level=0.8, scale=0.15):
    """Same random level and size change for a window's history and future, per sensor."""
    n, _, c = x.shape
    g, d = 1 + scale * torch.randn(n, 1, c, generator=rng), level * torch.randn(n, 1, c, generator=rng)
    return x * g + d, None if y is None else y * g + d


class BandAgreement:
    """How surprising each sensor is given the others, per cycle group, with each sensor left out in turn."""

    def __init__(self, x):
        z = self._spectrum(x)
        c = z.shape[-1]
        self.level = z[:, 0].real.mean(0)
        z = self._centre(z)
        self.mix = torch.zeros(c + 1, BANDS, c, c, dtype=torch.cfloat)
        self.precision = torch.zeros(c + 1, BANDS, c)
        for b in range(BANDS):
            q = z[:, EDGES[b]:EDGES[b + 1]].flatten(0, 1)
            cov = q.mH @ q / len(q)
            for k in range(c + 1):
                keep = [j for j in range(c) if j != k - 1]
                m = cov[keep][:, keep]
                p = torch.linalg.inv(m + (0.01 * m.diagonal().real.mean() + 1e-5) * torch.eye(len(keep)))
                d = p.diagonal().real
                for u, j in enumerate(keep):
                    self.mix[k, b, keep, j] = p[:, u] / d[u]
                    self.precision[k, b, j] = d[u]
        size = torch.tensor(EDGES).diff()
        m = torch.repeat_interleave(self.mix, size, 1).permute(1, 2, 0, 3).flatten(2)          # [cycles, c, (c+1)*c]
        self.real_mix = torch.cat([torch.cat([m.real, m.imag], 2), torch.cat([-m.imag, m.real], 2)], 1)
        band = torch.repeat_interleave(torch.arange(BANDS), size)
        self.averages = (band == torch.arange(BANDS)[:, None]).float() / size[:, None]

    @staticmethod
    def _spectrum(x):
        z = torch.fft.rfft(x * torch.hann_window(x.shape[1], periodic=True)[None, :, None], dim=1) / 6
        z[:, 0] = x.mean(1) + 0j
        return z

    def _centre(self, z):
        z = z.clone()
        z[:, 0] -= self.level
        return z

    def __call__(self, x):
        z = self._centre(self._spectrum(x))
        n, cycles, c = z.shape
        both = torch.cat([z.real, z.imag], -1).transpose(0, 1)                                  # [cycles, n, 2c]
        r = torch.bmm(both, self.real_mix).view(cycles, n, 2, c + 1, c).square().sum(2)
        energy = (self.averages @ r.flatten(1)).view(BANDS, n, c + 1, c).permute(1, 2, 0, 3)
        return (energy * self.precision + 1e-3).log().transpose(2, 3)                           # [n, c+1, c, bands]


class Scorer(nn.Module):
    """One member of the finder: a scorer shared by all sensors plus a small network on slow cycles."""

    def __init__(self, c=7):
        super().__init__()
        self.name = nn.Parameter(torch.zeros(c, 8))
        self.shared = nn.Sequential(nn.Linear(BANDS * 6 + 8, 96), nn.GELU(), nn.Dropout(0.3), nn.Linear(96, 48), nn.GELU())
        self.blame, self.fine = nn.Linear(48, 1), nn.Linear(48, 1)
        self.timing = nn.Sequential(nn.Dropout(0.2), nn.Linear(SLOW * 2 * c * 2, 128), nn.GELU(), nn.Dropout(0.4),
                                    nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, c + 1))
        self.register_buffer("others", ~torch.eye(c, dtype=torch.bool)[None, :, :, None])

    def forward(self, bands, slow):
        v = self.shared(torch.cat([self.compare(bands), self.name[None].expand(len(bands), -1, -1)], -1))
        return torch.cat([self.fine(v.mean(1)), self.blame(v).squeeze(-1)], 1) + self.timing(slow)

    def compare(self, bands):
        """Per sensor: its own surprise, and how the others look once it is left out."""
        own, rest, c = bands[:, 0], bands[:, 1:], bands.shape[2]
        worst, best = rest.masked_fill(~self.others, -9.0).amax(2), rest.masked_fill(~self.others, 9.0).amin(2)
        mean = (rest * self.others).sum(2) / (c - 1)
        return torch.cat([own, worst, mean, own.amax(1, keepdim=True) - worst, own.mean(1, keepdim=True) - mean, best], -1)


class StackedScorers:
    """The same trained scorers, evaluated together. Only for speed; results are unchanged."""

    def __init__(self, members):
        def stack(pick):
            layers = [pick(m) for m in members]
            return torch.stack([v.weight.detach().T for v in layers]), torch.stack([v.bias.detach() for v in layers])[:, None]
        self.first = members[0]
        self.names = torch.stack([m.name.detach() for m in members])[:, None]
        self.shared = [stack(lambda m, i=i: m.shared[i]) for i in (0, 3)]
        self.timing = [stack(lambda m, i=i: m.timing[i]) for i in (1, 4, 7)]
        self.fine, self.blame = stack(lambda m: m.fine), stack(lambda m: m.blame)

    def __call__(self, bands, slow):
        """[scorers, n, 1 + sensors] logits."""
        k, n, c = len(self.names), len(bands), bands.shape[2]
        v = torch.cat([self.first.compare(bands)[None].expand(k, -1, -1, -1), self.names.expand(-1, n, -1, -1)], -1).flatten(1, 2)
        for w, b in self.shared:
            v = F.gelu(torch.baddbmm(b, v, w))
        blame = torch.baddbmm(self.blame[1], v, self.blame[0]).view(k, n, c)
        fine = torch.baddbmm(self.fine[1], v.view(k, n, c, -1).mean(2), self.fine[0])
        s = slow[None].expand(k, -1, -1)
        for i, (w, b) in enumerate(self.timing):
            s = torch.baddbmm(b, s, w)
            s = F.gelu(s) if i < 2 else s
        return torch.cat([fine, blame], 2) + s


class Finder:
    """Average of several scorers. ``observe`` turns clean history into sensor readings."""

    def __init__(self, clean, early, observe, working, rng, members=5, epochs=15, folds=6, kinds=FINDER_KINDS):
        self.working, n = working, len(clean)

        def fresh(c, varied=True):
            x = observe(vary_levels(c, None, rng)[0] if varied else c, rng)
            sensor = torch.randint(working, (len(x),), generator=rng)
            bad = torch.rand(len(x), generator=rng) < 0.6
            return torch.where(bad[:, None, None], damage(x, sensor, self.relations, rng, kinds), x), torch.where(bad, sensor + 1, 0)

        varied = observe(vary_levels(clean, None, rng)[0], rng)
        self.relations, self.agreement = Relations(varied), BandAgreement(varied)
        # Scorers learn from agreement values of seasons that the agreement model did not see.
        fold = torch.arange(n) * folds // n
        held = [(fold == k).nonzero()[:, 0] for k in range(folds)]
        at = torch.arange(n)
        gap = 192
        models = [BandAgreement(varied[(at < h[0] - gap) | (at > h[-1] + gap)]) for h in held]
        a = torch.cat([m(fresh(clean[h])[0]) for m, h in zip(models, held)])
        s = self._slow(fresh(clean)[0])
        self.norm = (a.mean(0), a.std(0) + 1e-3, s.mean(0), s.std(0) + 1e-3)
        checks = [fresh(early, False) for _ in range(3)]
        cx, cl = torch.cat([x for x, _ in checks]), torch.cat([t for _, t in checks])
        self.members = []
        for _ in range(members):
            net = Scorer()
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=5e-2)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            for _ in range(epochs):
                net.train()
                rows = [(m(x), self._slow(x), t) for m, h in zip(models, held) for x, t in [fresh(clean[h])]]
                a, s, t = [torch.cat(v) for v in zip(*rows)]
                a, s = self._scale(a, s)
                for i in torch.randperm(len(a), generator=rng).split(128):
                    loss = F.cross_entropy(net(a[i], s[i]), t[i])
                    opt.zero_grad(); loss.backward(); opt.step()
                schedule.step()
            self.members.append(net.eval())
        self.stacked, self.temperature = StackedScorers(self.members), 1.0
        with torch.no_grad():
            raw = self.probabilities(cx).log()
        self.temperature = min((0.7, 1.0, 1.4, 2.0, 2.8, 4.0), key=lambda v: F.cross_entropy(raw / v, cl).item())

    def _slow(self, x):
        z = torch.fft.rfft(torch.cat([x, x - self.relations.estimate(x)], -1), dim=1)[:, :SLOW] / 10
        return torch.cat([z.real, z.imag], 1).flatten(1)

    def _scale(self, a, s):
        am, ad, sm, sd = self.norm
        return ((a - am) / ad).clamp(-6, 6), ((s - sm) / sd).clamp(-6, 6)

    @torch.no_grad()
    def probabilities(self, x):
        """[n, 8]: first "nothing is wrong", then one per sensor."""
        a, s = self._scale(self.agreement(x), self._slow(x))
        p = self.stacked(a, s).softmax(2).mean(0).clamp_min(1e-9)
        p = (p.log() / self.temperature).softmax(1)
        if self.working < p.shape[1] - 1:                      # a sensor already known to be lost cannot be blamed
            p = torch.cat([p[:, :self.working + 1], torch.zeros_like(p[:, self.working + 1:])], 1)
            p = p / p.sum(1, keepdim=True)
        return p

    def calibrate(self, normal, false_alarm=0.05):
        """Alarm (a warning only) when "nothing is wrong" is less likely than in 95% of normal windows."""
        self.alarm_limit = self.probabilities(normal)[:, 0].quantile(false_alarm).item()
        return self


def train_forecaster(route, clean, y, early, early_y, observe, working, seed, epochs=12, varied=True):
    """Routes: ``ordinary``, ``hidden`` (Stage 1), ``fault_training`` (strong simple baseline)."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    relations = Relations(observe(vary_levels(clean, None, rng)[0] if varied else clean, rng))
    model = StateForecaster()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ex = observe(early, rng)
    sensor = torch.randint(working, (len(ex),), generator=rng)
    check = {"ordinary": (ex, None), "hidden": (ex, hide_one(sensor)),
             "fault_training": (damage(ex, sensor, relations, rng, FINDER_KINDS), None)}[route]
    best, keep = math.inf, None
    for _ in range(epochs):
        model.train()
        for i in torch.randperm(len(clean), generator=rng).split(128):
            c, t = vary_levels(clean[i], y[i], rng) if varied else (clean[i], y[i])
            x, n = observe(c, rng), len(i)
            hidden, sensor, u = torch.zeros(n, 7, dtype=torch.bool), torch.randint(working, (n,), generator=rng), torch.rand(n, generator=rng)
            if route == "hidden":
                hidden = hide_one(sensor) & (u < 2 / 3)[:, None]
            if route == "fault_training":
                x = torch.where((u < 0.5)[:, None, None], damage(x, sensor, relations, rng, FINDER_KINDS), x)
            mean, log_var, seen, h = model.encode(x, hidden)
            state = mean + torch.randn(mean.shape, generator=rng) * (0.5 * log_var).exp()
            loss = (model.decode(state, seen, h)[0] - t).square().mean() + 1e-3 * state_loss(mean, log_var)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            score = ((model(ex) - early_y).square().mean() + (model(*check) - early_y).square().mean()).item()
        if score < best:
            best, keep = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(keep)
    return model.eval()


@torch.no_grad()
def repair_forecast(ordinary, hidden, finder, x, act_limit=ACT_LIMIT):
    """Online path. Returns both forecasts, the warning, the suspect and whether the repair was used."""
    before = ordinary(x)
    p = finder.probabilities(x)
    sure, suspect = p[:, 1:].max(1)
    act = sure > act_limit
    after = before.clone()
    if act.any():
        after[act] = hidden(x[act], hide_one(suspect[act], x.shape[-1]))
    return {"before": before, "after": after, "probabilities": p, "alarm": p[:, 0] < finder.alarm_limit,
            "suspect": suspect, "sure": sure, "repaired": act}
