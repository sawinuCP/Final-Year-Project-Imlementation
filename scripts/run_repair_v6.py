"""Train and score version 6 on ETTh1.

  develop       training and validation months only, two periods (A, B); used to choose the design
  published     oil temperature from working sensors, on the standard ETTh1 split
  sensorfault   the oil temperature version of SensorFault-Bench, on its 60/20/20 split
  lost, noisy   our own task: broken shortcuts and single sensor faults
The last four are the final test: docs/REPAIR_V6_PROTOCOL.md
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
from src.repair_v5.sensorfault_bench import FAULTS, broken
from src.repair_v5.system import observe
from src.repair_v6.baselines import seven_on_faults
from src.repair_v6.system import RepairSystem, average, wear

LAST = 17420 - 191                                        # number of 192-hour windows in ETTh1


def splits(task, period):
    """Row ranges for training, calibration and each scored period, and the ages of the trusted week."""
    ages = (14, 45, 90)
    if task == "develop":
        return ((0, 8640), (8640, 9360), {"A": (9552, 11520)}, ages) if period == "A" else ((3600, 11520), (2880, 3600), {"B": (1250, 2688)}, (14, 45))
    if task == "published":                                # test inputs may reach 96 hours back, as in the papers
        return (0, 8640), (8544, 9360), {"test": (11424, 14400)}, ages
    if task == "sensorfault":                              # window starts are split 60/20/20
        a, b = int(0.6 * LAST), int(0.8 * LAST)
        return (0, a + 191), (a, a + 960), {"test": (b, 17420)}, ages
    return (0, 8640), (8640, 9360), {"test": (11520, 14400), "later": (14400, 17420)}, ages


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("develop", "published", "sensorfault", "lost", "noisy")), p.add_argument("seed", type=int)
    p.add_argument("--case", choices=("lost", "noisy", "plain"), default="plain", help="develop only")
    p.add_argument("--period", choices=("A", "B"), default="A", help="develop only")
    p.add_argument("--out", type=Path, default=Path("runs/v6_final"))
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    case = a.case if a.task == "develop" else a.task if a.task in ("lost", "noisy") else "plain"
    fit, check, scored, ages = splits(a.task, a.period)
    raw = pd.read_csv("data/raw/ETTh1.csv").iloc[:, 1:].to_numpy(np.float32)
    past = raw[slice(*fit)]
    data, real = torch.tensor((raw - past.mean(0)) / past.std(0)), torch.ones(len(raw), dtype=torch.bool)
    if case == "plain":
        see, working = (lambda b, rng, shift=None: b), 7   # real readings: no added shortcut, no added noise
    else:
        see, working = functools.partial(observe, ot_bias=None if case == "lost" else 0.3), 6 if case == "lost" else 7
    start = time.time()
    clean, early = windows(data, real, *fit, 2, None, rng), windows(data, real, *check, 2, None, rng)
    system = RepairSystem(clean, early, see, working, rng)
    rival = seven_on_faults(clean, see, working, system.relations, rng)
    seconds, rows = time.time() - start, []

    for period, span in scored.items():
        own = case != "plain" or a.task == "develop"
        shifts = (None,) if a.task == "published" else (None, *FAULTS) if a.task == "sensorfault" else \
                 (None, *(SHORTCUT_BREAKS if case != "plain" else ()), *SENSOR_FAULTS, *(("several",) if a.task == "develop" else ()))
        for age in ages:
            b = windows(data, real, *span, 4 if own else 1, age)
            for shift in shifts:
                x = see(b, rng, shift if shift in SHORTCUT_BREAKS else None)
                if a.task == "sensorfault" and shift:
                    x = broken(x, shift, rng)
                elif shift in SENSOR_FAULTS:
                    x = x.replace(now=sensor_fault(x.now, shift, torch.randint(working, (len(b),), generator=rng), rng))
                elif shift == "several":
                    x = wear(x, working, system.relations, rng)
                r = system(x)
                out = {"version 6": r["v6"], "version 5": r["v5"], "no repair": r["before"], "iTransformer, sensor hiding": r["network"],
                       "iTransformer, fault training": average(rival, x), "average of version 5 and iTransformer": r["average"],
                       "old reading": b.ref[:, -1:].expand_as(b.future), "last value": x.now[:, -1:, -1].expand_as(b.future)}
                error = {k: (v - b.future).square().mean(1) for k, v in out.items()}
                rows.append({"task": a.task, "case": case, "seed": a.seed, "period": period, "age": age, "shift": shift or "normal", "windows": len(b),
                             "mse": {k: v.mean().item() for k, v in error.items()},
                             "blocks": {k: [round(q.sum().item(), 4) for q in v.split(48 if own else 192)] for k, v in error.items()}})
    a.out.mkdir(parents=True, exist_ok=True)
    name = f"{a.task}_{case}_{a.period}_{a.seed}" if a.task == "develop" else f"{a.task}_{a.seed}"
    (a.out / f"{name}.json").write_text(json.dumps(rows))
    print(name, round(seconds), "s to train", round(time.time() - start), "s in total", flush=True)


if __name__ == "__main__":
    main()
