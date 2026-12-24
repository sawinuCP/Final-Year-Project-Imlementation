"""CausalTSF-Repair v5: read the target from how the sensors changed since it was last trusted.

Stage 1: a virtual target sensor. One small formula per case "sensor k is hidden", chosen by blocked
         cross-validation, turns the change of the other sensors into the change of the target.
Stage 2: a learned finder gives a probability to "nothing is wrong" and to each sensor.
Stage 3: the forecast is repaired by weighting the forecasts made without each suspect.
"""

from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F

from src.repair_v3.task import observe as observe_sensors
from src.repair_v4 import finder as v4_finder
from src.repair_v4.system import ACT_LIMIT, FINDER_KINDS, SLOW, BandAgreement, Scorer, StackedScorers

BLOCKS = 7


def observe(b, rng, shift=None, ot_bias=None):
    """What the sensors report. The trusted days carry the normal shortcut and a target that was still known."""
    trusted = observe_sensors(b.trusted, rng)
    trusted[..., -1] = b.trusted[..., -1]
    return b.replace(now=observe_sensors(b.now, rng, shift, ot_bias), trusted=trusted)


def solve(x, y, ridge):
    return torch.linalg.solve(x.T @ x / len(x) + ridge * torch.eye(x.shape[1]), x.T @ y / len(x))


def blocked_error(x, y, ridge, blocks):
    errors = []
    for i, h in enumerate(blocks):
        rest = torch.cat([b for j, b in enumerate(blocks) if j != i])
        errors.append((x[h] @ solve(x[rest], y[rest], ridge) - y[h]).square().mean())
    return torch.stack(errors).mean().item()


def growth(b):
    """How fast the true target level moves away from its trusted average: variance = s0 + s1 * age."""
    moved = (b.truth - b.ref[:, -1]).square()
    return solve(torch.stack([torch.ones(len(b)), b.age], 1), moved[:, None], 0.0)[:, 0]


def usual(spread, age):
    return (spread[0] + spread[1] * age).clamp_min(0.05)


class VirtualTarget:
    """Forecast of the target when the sensors in ``hidden`` may not be used."""

    def __init__(self, b, hidden, sharpness=3):
        self.usable = [k for k in range(b.now.shape[2]) if k not in hidden]
        d, blocks = len(self.usable), list(torch.arange(len(b)).chunk(BLOCKS))
        x, y = self._inputs((b.now - b.ref[:, None]).mean(1, keepdim=True), b)[:, 0], (b.truth - b.ref[:, -1])[:, None]
        # Fresh memories leave little to explain, so every window counts relative to the usual change for its age.
        w = usual(growth(b), b.age).rsqrt()[:, None]
        w = w / w.square().mean().sqrt()
        x, y = x * w, y * w
        errors, weights = [], []
        for r in range(d + 1):
            for cols in itertools.combinations(range(d), r):
                cols = [*cols, d]
                e, ridge = min((blocked_error(x[:, cols], y, v, blocks), v) for v in (1e-3, 1e-2, 1e-1))
                full = torch.zeros(d + 1)
                full[cols] = solve(x[:, cols], y, ridge)[:, 0]
                errors.append(e)
                weights.append(full)
        # Average the formulas; one that predicts unseen seasons worse than the best counts less.
        errors = torch.tensor(errors)
        share = (-sharpness * (errors / errors.min() - 1)).softmax(0)
        self.weight, self.error = share @ torch.stack(weights), (share @ errors).item()
        level, shape = self._read(b)
        left = b.future - level[:, None]
        ridge = min((0.03, 0.1, 0.3, 1.0, 3.0), key=lambda v: blocked_error(shape, left, v, blocks))
        self.head = solve(shape, left, ridge)

    def _inputs(self, change, b):
        """Sensor changes, and the pull of an old level back to the long-run average."""
        pull = (b.ref[:, -1] * b.age / 90)[:, None, None].expand(-1, change.shape[1], 1)
        return torch.cat([change[..., self.usable], pull], 2)

    def level(self, b):
        return self._read(b)[0]

    def _read(self, b):
        hourly = self._inputs(b.now - b.ref[:, None], b) @ self.weight + b.ref[:, -1:]
        level = hourly.mean(1)
        old = b.old[..., -1]
        return level, torch.cat([hourly - level[:, None], old - old.mean(1, keepdim=True)], 1)

    def __call__(self, b):
        level, shape = self._read(b)
        return level[:, None] + shape @ self.head


def damage(b, sensor, relations, rng, kinds=FINDER_KINDS):
    """Break one sensor per window. Only the current readings change, never the trusted ones.

    Half of the windows are damaged as a change since the trusted days and half as whole readings,
    because a link that reverses also reverses the level that was there before.
    ``relations`` holds one fitted relation for each of the two.
    """
    ref = b.ref[:, None]
    change = v4_finder.damage(b.now - ref, sensor, relations[0], rng, kinds) + ref
    whole = v4_finder.damage(b.now, sensor, relations[1], rng, kinds)
    return b.replace(now=torch.where(torch.rand(len(b), 1, 1, generator=rng) < 0.5, change, whole))


def vary_levels(b, rng, size):
    """Give every working sensor its own small extra drift, so the finder tolerates new operating levels."""
    extra = size * torch.randn(len(b), 1, b.now.shape[2], generator=rng)
    return b.replace(now=b.now + extra * (b.now != 0).any(1, keepdim=True))


class Finder:
    """Average of several scorers. They see changes since the trusted days, so slow drift does not look like a fault."""

    def __init__(self, clean, early, see, working, rng, members=5, epochs=15, folds=6, kinds=FINDER_KINDS, level=0.3):
        self.working, n = working, len(clean)
        seen = vary_levels(see(clean, rng), rng, level)
        self.relations = v4_finder.Relations(seen.now - seen.ref[:, None]), v4_finder.Relations(seen.now)

        def fresh(c, extra=level):
            x, sensor = vary_levels(see(c, rng), rng, extra), torch.randint(working, (len(c),), generator=rng)
            bad = torch.rand(len(c), generator=rng) < 0.6
            broken = damage(x, sensor, self.relations, rng, kinds)
            return x.replace(now=torch.where(bad[:, None, None], broken.now, x.now)), torch.where(bad, sensor + 1, 0)

        normal = self._view(seen)
        self.agreement, channels = BandAgreement(normal), normal.shape[2]
        self.all = v4_finder.Relations(normal)
        fold, at = torch.arange(n) * folds // n, torch.arange(n)
        held = [(fold == k).nonzero()[:, 0] for k in range(folds)]
        models = [BandAgreement(normal[(at < h[0] - 192) | (at > h[-1] + 192)]) for h in held]

        def draw():
            rows = [(self._surprise(m, x), self._slow(x), t) for m, h in zip(models, held) for x, t in [fresh(clean[h])]]
            return [torch.cat(v) for v in zip(*rows)]

        a, s, _ = draw()
        self.norm = (a.mean(0), a.std(0) + 1e-3, s.mean(0), s.std(0) + 1e-3)
        self.members = []
        for _ in range(members):
            net = Scorer(channels)
            net.shared[0] = torch.nn.Linear(6 * a.shape[3] + 8, 96)            # bands now and in the trusted days
            net.timing[1] = torch.nn.Linear(s.shape[1], 128)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=5e-2)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            for _ in range(epochs):
                a, s, t = draw()
                a, s = self._scale(a, s)
                for i in torch.randperm(len(a), generator=rng).split(128):
                    loss = F.cross_entropy(net(a[i], s[i]), t[i])
                    opt.zero_grad(); loss.backward(); opt.step()
                schedule.step()
            self.members.append(net.eval())
        self.stacked, self.temperature = StackedScorers(self.members), 1.0
        checks = [fresh(early, 0.0) for _ in range(3)]
        raw, truth = torch.cat([self.probabilities(x) for x, _ in checks]).log(), torch.cat([t for _, t in checks])
        self.temperature = min((0.7, 1.0, 1.4, 2.0, 2.8, 4.0), key=lambda v: F.cross_entropy(raw / v, truth).item())

    @staticmethod
    def _view(b):
        """Change of every sensor since the trusted days, plus the trusted daily pattern of the target."""
        ref = b.ref[:, None]
        now = b.now - ref
        if (b.now[..., -1] == 0).all():                   # a lost target has no change to show
            now = torch.cat([now[..., :-1], torch.zeros_like(now[..., -1:])], -1)
        return torch.cat([now, b.old[..., -1:] - ref[..., -1:]], -1)

    def _surprise(self, model, b):
        """How odd each sensor looks now, and how much odder than in its own trusted days."""
        now, before = model(self._view(b)), model(self._view(self._trusted(b)))
        return torch.cat([now, now - before], 3)

    @staticmethod
    def _trusted(b):
        """The last trusted window, seen the way the current one is seen."""
        old = b.old.clone()
        if (b.now[..., -1] == 0).all():
            old[..., -1] = 0
        return b.replace(now=old)

    def _slow(self, b):
        parts = []
        for x in (self._view(b), self._view(self._trusted(b))):
            z = torch.fft.rfft(torch.cat([x, x - self.all.estimate(x)], -1), dim=1)[:, :SLOW] / 10
            parts += [z.real.flatten(1), z.imag.flatten(1)]
        return torch.cat([*parts, b.ref[:, -1:], b.age[:, None] / 90], 1)

    def _scale(self, a, s):
        am, ad, sm, sd = self.norm
        return ((a - am) / ad).clamp(-6, 6), ((s - sm) / sd).clamp(-6, 6)

    @torch.no_grad()
    def probabilities(self, b):
        """[n, 1 + working sensors]: "nothing is wrong", then one per sensor that can be blamed."""
        p = self.stacked(*self._scale(self._surprise(self.agreement, b), self._slow(b))).softmax(2).mean(0).clamp_min(1e-9)
        return (p.log() / self.temperature)[:, :self.working + 1].softmax(1).clamp_min(1e-12)

    def calibrate(self, normal, false_alarm=0.05):
        self.alarm_limit = self.probabilities(normal)[:, 0].quantile(false_alarm).item()
        return self


class RepairSystem:
    def __init__(self, clean, early, see, working, rng, level=0.3):
        lost = [] if working == clean.now.shape[2] else [clean.now.shape[2] - 1]
        seen = see(clean, rng)
        self.readers = [VirtualTarget(seen, lost)] + [VirtualTarget(seen, lost + [k]) for k in range(working)]
        self.finder = Finder(clean, early, see, working, rng, level=level)

        self.spread = growth(seen)
        self.doubt = torch.tensor([r.error for r in self.readers])

    def plausible(self, b):
        """How believable the target change implied by each reader is, for the time since the trusted days.

        The log of a heavy-tailed density (Student t, 4 degrees of freedom) whose width grows with age as in training.
        """
        change = torch.stack([r.level(b) for r in self.readers], 1) - b.ref[:, -1:]
        width = usual(self.spread, b.age)[:, None] + self.doubt
        return -2.5 * (1 + change.square() / width / 4).log() - 0.5 * width.log()

    @torch.no_grad()
    def __call__(self, b, check=True):
        """``soft`` weights every forecast by the finder's probabilities; ``hard`` acts only above ``ACT_LIMIT``."""
        p = first = self.finder.probabilities(b)
        if check:
            p = (p.log() + self.plausible(b)).softmax(1)
        options = torch.stack([r(b) for r in self.readers], 1)
        sure, suspect = p[:, 1:].max(1)
        act = sure > ACT_LIMIT
        hard = torch.where(act[:, None], options[torch.arange(len(b)), suspect + 1], options[:, 0])
        return {"before": options[:, 0], "soft": (p[..., None] * options).sum(1), "hard": hard, "options": options,
                "probabilities": p, "alarm": first[:, 0] < self.finder.alarm_limit, "suspect": suspect, "repaired": act}
