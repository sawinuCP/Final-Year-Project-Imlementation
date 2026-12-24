"""Compare the frozen version 5 with established forecasters on ETTh1. Plan: docs/REPAIR_V5_BENCHMARK_PLAN.md

  published     oil temperature from working sensors, on the standard ETTh1 split
  sensorfault   the oil temperature version of SensorFault-Bench, on its 60/20/20 split
  lost, noisy   our own task on ETTh1, every method with version 5's readings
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
from src.repair_v3.task import SENSOR_FAULTS, SHORTCUT_BREAKS, sensor_fault
from src.repair_v5.data import windows
from src.repair_v5.forecasters import KINDS, Informed, Published, best_of, predict
from src.repair_v5.sensorfault_bench import FAULTS, broken
from src.repair_v5.system import RepairSystem, observe

AGES = (14, 45, 90)
LAST = 17420 - 191                                        # number of 192-hour windows in ETTh1


def splits(task):
    """Row ranges for training, validation and each scored period; windows stay inside them."""
    if task == "published":                                # test inputs may reach 96 hours back, as in the papers
        return (0, 8640), (8544, 11520), {"test": (11424, 14400)}
    if task == "sensorfault":                              # window starts are split 60/20/20
        a, b = int(0.6 * LAST), int(0.8 * LAST)
        return (0, a + 191), (a, b + 191), {"test": (b, 17420)}
    return (0, 8640), (8640, 11520), {"test": (11520, 14400), "later": (14400, 17420)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("published", "sensorfault", "lost", "noisy")), p.add_argument("seed", type=int)
    p.add_argument("--out", type=Path, default=Path("runs/v5_benchmark"))
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    fit, check, scored = splits(a.task)
    raw = pd.read_csv("data/raw/ETTh1.csv").iloc[:, 1:].to_numpy(np.float32)
    past = raw[slice(*fit)]
    data, real = torch.tensor((raw - past.mean(0)) / past.std(0)), torch.ones(len(raw), dtype=torch.bool)
    get = lambda rows, stride, age=None: windows(data, real, *rows, stride, age, rng)

    own = a.task in ("lost", "noisy")
    if own:
        see, working = functools.partial(observe, ot_bias=None if a.task == "lost" else 0.3), 6 if a.task == "lost" else 7
    else:
        see, working = (lambda b, rng, shift=None: b), 7   # real readings: no added shortcut, no added noise
    start, clean, val = time.time(), get(fit, 2), get(check, 1)
    cut = len(val) // 4
    system = RepairSystem(clean, val[torch.arange(0, cut, 2)], see, working, rng, level=0.0)
    system.finder.calibrate(see(val[torch.arange(cut + 192, len(val), 4)], rng))
    print(a.task, a.seed, "version 5", round(time.time() - start), "s", flush=True)

    nets, every, some = {}, get(fit, 1), val[torch.arange(0, len(val), 2)]
    for kind in KINDS:
        if not own:
            nets[kind] = best_of(lambda: Published(kind), every, some, see, working, rng)
            nets[f"{kind} faults"] = best_of(lambda: Published(kind), every, some, see, working, rng, faults=True)
        else:
            nets[f"{kind} informed"] = best_of(lambda: Informed(kind), clean, some, see, working, rng)
        nets[f"{kind} informed faults"] = best_of(lambda: Informed(kind), clean, some, see, working, rng, faults=True)
        print(a.task, a.seed, kind, round(time.time() - start), "s", flush=True)

    rows = []
    for period, span in scored.items():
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
                       "last value": x.now[:, -1:, -1].expand_as(b.future), "last day": x.now[:, -24:, -1].repeat(1, 4),
                       **{k: predict(net, x) for k, net in nets.items()}}
                error = {k: (v - b.future).square().mean(1) for k, v in out.items()}
                rows.append({"task": a.task, "seed": a.seed, "period": period, "age": age, "shift": shift or "normal", "windows": len(b),
                             "mse": {k: v.mean().item() for k, v in error.items()},
                             "blocks": {k: [round(q.sum().item(), 4) for q in v.split(48 if own else 192)] for k, v in error.items()}})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.task}_{a.seed}.json").write_text(json.dumps(rows))
    print(a.task, a.seed, "done", round(time.time() - start), "s", flush=True)


if __name__ == "__main__":
    main()
