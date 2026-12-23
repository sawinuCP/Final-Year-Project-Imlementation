"""Stage 2 monitor and Stage 3 repair.

The monitor models how normal sensor histories move together. An alarm means
the sensors disagree. The suspect is the one whose removal best restores
agreement among the rest. Repair hides that sensor and forecasts again.
"""

from __future__ import annotations

import torch


class AgreementMonitor:
    def __init__(self, block: int = 2, shrink: float = 0.02, false_alarm: float = 0.05):
        self.block, self.shrink, self.false_alarm = block, shrink, false_alarm

    def _features(self, x):
        return x.unfold(1, self.block, self.block).mean(-1).transpose(1, 2).double()  # [N, sensors, blocks]

    def fit(self, train_x):
        f = self._features(train_x)
        self.sensors, self.blocks = f.shape[1:]
        flat = f.flatten(1)
        self.mean = flat.mean(0)
        cov = torch.cov(flat.T)
        cov = (1 - self.shrink) * cov + self.shrink * torch.diag(cov.diagonal()) + 1e-4 * torch.eye(len(cov), dtype=cov.dtype)
        self.gain, self.precision = {}, {}
        for removed in range(-1, self.sensors):
            for j in range(self.sensors):
                if j == removed:
                    continue
                own = torch.arange(j * self.blocks, (j + 1) * self.blocks)
                rest = torch.cat([torch.arange(k * self.blocks, (k + 1) * self.blocks)
                                  for k in range(self.sensors) if k not in (j, removed)])
                gain = torch.linalg.solve(cov[rest][:, rest], cov[rest][:, own])
                left = cov[own][:, own] - cov[own][:, rest] @ gain
                self.gain[removed, j] = (rest, own, gain)
                self.precision[removed, j] = torch.linalg.inv(left) / self.blocks
        return self

    def _disagreement(self, x, removed):
        """[N, sensors]: how surprising each sensor is given the others, with one sensor left out."""
        z = self._features(x).flatten(1) - self.mean
        out = torch.zeros(len(x), self.sensors, dtype=torch.double)
        for j in range(self.sensors):
            if j != removed:
                rest, own, gain = self.gain[removed, j]
                r = z[:, own] - z[:, rest] @ gain
                out[:, j] = ((r @ self.precision[removed, j]) * r).sum(1)
        return out

    def calibrate(self, normal_x):
        middle = torch.stack([self._disagreement(normal_x, k).median(0).values for k in range(-1, self.sensors)])
        self.scale = torch.where(middle > 1e-5, middle, torch.ones_like(middle))   # a lost sensor has no spread
        score = self.score(normal_x)
        n = len(score)
        rank = min(n, int(torch.ceil(torch.tensor((n + 1) * (1 - self.false_alarm)))))
        self.limit = score.sort().values[rank - 1]
        return self

    def score(self, x):
        return (self._disagreement(x, -1) / self.scale[0]).max(1).values

    def suspect(self, x):
        """The sensor whose removal leaves the smallest worst disagreement."""
        left = [(self._disagreement(x, k) / self.scale[k + 1]).max(1).values for k in range(self.sensors)]
        return torch.stack(left, 1).argmin(1)


def hide_one(sensor, sensors=7):
    return torch.nn.functional.one_hot(sensor, sensors).bool()


@torch.no_grad()
def repair_forecast(forecaster, state_model, monitor, x):
    """Online path. The ordinary forecaster is untouched; only alarmed windows are repaired."""
    before = forecaster(x)
    score = monitor.score(x)
    alarm = score > monitor.limit
    after, suspect = before.clone(), torch.full((len(x),), -1)
    if alarm.any():
        suspect[alarm] = monitor.suspect(x[alarm])
        after[alarm] = state_model(x[alarm], hide_one(suspect[alarm], x.shape[-1]))
    return {"before": before, "after": after, "score": score, "alarm": alarm, "suspect": suspect}
