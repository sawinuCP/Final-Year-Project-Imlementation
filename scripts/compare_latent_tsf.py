"""Frozen version 5 against LatentTSF on ETTh1. Plan: docs/LATENTTSF_PLAN.md

  published     oil temperature from working sensors, standard ETTh1 split, 96 hours in
  sensorfault   the oil temperature version of SensorFault-Bench, on its 60/20/20 split
  lost, noisy   our own task: broken links and sensor faults

Splits, windows, version 5's training and damage are those of scripts/benchmark_repair_v5.py.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_repair_v5 import AGES, splits
from src.latent_tsf.model import KINDS, SENSORS, LatentTSF, fit, train_coder
from src.repair_v3.task import SENSOR_FAULTS, SHORTCUT_BREAKS, sensor_fault
from src.repair_v4 import finder as v4_finder
from src.repair_v5.data import FIRST, HORIZON, LOOKBACK, windows
from src.repair_v5.sensorfault_bench import FAULTS, broken
from src.repair_v5.system import RepairSystem, damage, observe

RECIPES = {"authors": {"rate": 3e-4, "batch": 256}, "ours": {"rate": 1e-3, "batch": 64}}      # the better one on validation is kept


class Latent(torch.nn.Module):
    """LatentTSF on our windows. ``informed``: it also sees the trusted week, its levels and its age, like version 5."""

    def __init__(self, kind, coder, informed):
        super().__init__()
        self.informed = informed
        self.net = LatentTSF(kind, LOOKBACK * (2 if informed else 1), coder, 0, SENSORS + 1 if informed else 0)

    def inputs(self, b):
        if not self.informed:
            return b.now, None, None
        ref = b.ref[:, None]
        return torch.cat([b.old - ref, b.now - ref], 1), None, torch.cat([b.ref, b.age[:, None] / 90], 1)

    def forward(self, b):
        y = self.net(*self.inputs(b))[..., -1]
        return y + b.ref[:, -1:] if self.informed else y

    def loss(self, b, every):
        goal = every - b.ref[:, None] if self.informed else every
        x, marks, known = self.inputs(b)
        return self.net.loss(x, goal, marks, known)


@torch.no_grad()
def predict(net, b):
    net.eval()
    return torch.cat([net(b[i]) for i in torch.arange(len(b)).split(512)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("published", "sensorfault", "lost", "noisy")), p.add_argument("seed", type=int)
    p.add_argument("--out", type=Path, default=Path("runs/latent_tsf")), p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dry", action="store_true", help="score the validation months only, to test the program")
    a = p.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    rng, start = torch.Generator().manual_seed(a.seed), time.time()
    train_rows, check_rows, scored = splits(a.task)
    raw = pd.read_csv("data/raw/ETTh1.csv").iloc[:, 1:].to_numpy(np.float32)
    past = raw[slice(*train_rows)]
    data, real = torch.tensor((raw - past.mean(0)) / past.std(0)), torch.ones(len(raw), dtype=torch.bool)
    get = lambda rows, stride, age=None: windows(data, real, *rows, stride, age, rng)

    def future(rows, stride):                              # the same windows, but the future of all sensors: LatentTSF learns to predict all
        first = torch.arange(max(rows[0], FIRST), min(rows[1], len(data)) - LOOKBACK - HORIZON + 1, stride)
        return data[first[:, None] + LOOKBACK + torch.arange(HORIZON)]

    own = a.task in ("lost", "noisy")
    if own:
        see, working = functools.partial(observe, ot_bias=None if a.task == "lost" else 0.3), 6 if a.task == "lost" else 7
    else:
        see, working = (lambda b, rng, shift=None: b), 7
    clean, val = get(train_rows, 2), get(check_rows, 1)
    cut = len(val) // 4
    system = RepairSystem(clean, val[torch.arange(0, cut, 2)], see, working, rng, level=0.0)
    system.finder.calibrate(see(val[torch.arange(cut + 192, len(val), 4)], rng))
    print(a.task, a.seed, "version 5", round(time.time() - start), "s", flush=True)

    every, some = get(train_rows, 1), torch.arange(0, len(val), 2)
    futures = {id(clean): future(train_rows, 2), id(every): future(train_rows, 1)}
    val_some = val[some]
    seen = see(clean, rng)
    relations = v4_finder.Relations(seen.now - seen.ref[:, None]), v4_finder.Relations(seen.now)
    assert torch.equal(futures[id(clean)][..., -1], clean.future) and torch.equal(futures[id(every)][..., -1], every.future)

    def practise(b, faults):
        x = see(b, rng)
        if not faults:
            return x
        bad = damage(x, torch.randint(working, (len(b),), generator=rng), relations, rng)
        return x.replace(now=torch.where(torch.rand(len(b), 1, 1, generator=rng) < 0.5, bad.now, x.now))

    def rows_of(b, ahead):                                 # everything the encoder will meet: readings now, the trusted week and the real future
        x, ref = see(b, rng), b.ref[:, None]
        return torch.cat([(q - ref).flatten(0, 1) for q in (x.now, x.old, ahead)])

    coders = {}
    if not own:
        coders[False] = train_coder(data[slice(*train_rows)], data[slice(*check_rows)], rng)
    checks = rows_of(val_some, future(check_rows, 1)[some])
    coders[True] = train_coder(rows_of(clean, futures[id(clean)]), checks[torch.randperm(len(checks), generator=rng)[:50000]], rng)
    print(a.task, a.seed, "autoencoders", {k: (round(v[1], 4), v[2]) for k, v in coders.items()}, round(time.time() - start), "s", flush=True)

    nets, notes = {}, {}
    plans = [(True, False), (True, True)] if own else [(False, False), (False, True), (True, True)]
    for kind in KINDS:
        for informed, faults in plans:
            source, name = clean if informed else every, f"LatentTSF {kind}" + " informed" * informed + " faults" * faults
            check, tried = practise(val_some, faults), []
            for recipe, options in RECIPES.items():
                net = Latent(kind, coders[informed][0], informed)
                tried.append((*fit(net, lambda i: (practise(source[i], faults), futures[id(source)][i]), len(source),
                                   lambda n: (predict(n, check) - val_some.future).square().mean().item(), rng, **options), recipe))
            nets[name], best, epochs, recipe = min(tried, key=lambda t: t[1])
            notes[name] = {"validation": {t[3]: round(t[1], 4) for t in tried}, "epochs": {t[3]: t[2] for t in tried}}
            print(a.task, a.seed, name, notes[name], round(time.time() - start), "s", flush=True)

    rows = []
    for period, span in ({"validation": check_rows} if a.dry else scored).items():
        shifts = (None, *SHORTCUT_BREAKS, *SENSOR_FAULTS) if own else (None, *FAULTS) if a.task == "sensorfault" else (None,)
        for age in AGES:
            b = get(span, 4 if own else 1, age)
            for shift in shifts:
                if own:
                    x = see(b, rng, shift if shift in SHORTCUT_BREAKS else None)
                    if shift in SENSOR_FAULTS:
                        x = x.replace(now=sensor_fault(x.now, shift, torch.randint(working, (len(b),), generator=rng), rng))
                else:
                    x = broken(b, shift, rng) if shift else b
                r = system(x)
                out = {"version 5": r["soft"], "no repair": r["before"], "old reading": b.ref[:, -1:].expand_as(b.future),
                       **{k: predict(net, x) for k, net in nets.items()}}
                error = {k: (v - b.future).square().mean(1) for k, v in out.items()}
                rows.append({"task": a.task, "seed": a.seed, "period": period, "age": age, "shift": shift or "normal", "windows": len(b),
                             "mse": {k: v.mean().item() for k, v in error.items()},
                             "blocks": {k: [round(q.sum().item(), 4) for q in v.split(48 if own else 192)] for k, v in error.items()}})
    out = a.out / "dry" if a.dry else a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.task}_{a.seed}.json").write_text(json.dumps({"notes": notes, "coders": {str(k): v[1] for k, v in coders.items()}, "rows": rows}))
    print(a.task, a.seed, "done", round(time.time() - start), "s", flush=True)


if __name__ == "__main__":
    main()
