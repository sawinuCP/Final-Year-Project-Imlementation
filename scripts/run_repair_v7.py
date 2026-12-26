"""Train and score version 7, with versions 5 and 6 and the rivals trained in the same run.

  lost, noisy   our own task on ETTh1: broken shortcuts and single sensor faults
  published     oil temperature from working sensors, on the standard ETTh1 split
  sensorfault   the oil temperature version of SensorFault-Bench, on its 60/20/20 split
  unseen        our own task on the reserved last year of a Beijing station (--station, --case)
The rules of the test are in docs/REPAIR_V7_PROTOCOL.md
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
from src.repair_v5.data import AIR_PERIODS, series, windows
from src.repair_v5.sensorfault_bench import FAULTS, broken
from src.repair_v5.system import observe
from src.repair_v6 import system as v6
from src.repair_v6.baselines import seven_on_faults
from src.repair_v7 import system as v7

LAST = 17420 - 191                                        # number of 192-hour windows in ETTh1
AGES = (14, 45, 90)


def splits(task):
    """Row ranges for training, calibration and each scored period."""
    if task == "published":                                # test inputs may reach 96 hours back, as in the papers
        return (0, 8640), (8544, 9360), {"test": (11424, 14400)}
    if task == "sensorfault":                              # window starts are split 60/20/20
        a, b = int(0.6 * LAST), int(0.8 * LAST)
        return (0, a + 191), (a, a + 960), {"test": (b, 17420)}
    if task == "unseen":
        return AIR_PERIODS["train"], (17544, 18264), {"final": AIR_PERIODS["final"]}
    return (0, 8640), (8640, 9360), {"test": (11520, 14400), "later": (14400, 17420)}


def readings(task, station, fit):
    if task == "unseen":
        return series(station)
    raw = pd.read_csv("data/raw/ETTh1.csv").iloc[:, 1:].to_numpy(np.float32)
    past = raw[slice(*fit)]
    return torch.tensor((raw - past.mean(0)) / past.std(0)), torch.ones(len(raw), dtype=torch.bool)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("lost", "noisy", "published", "sensorfault", "unseen")), p.add_argument("seed", type=int)
    p.add_argument("--station", default="Tiantan", help="unseen only")
    p.add_argument("--case", choices=("lost", "noisy"), default="lost", help="unseen only")
    p.add_argument("--out", type=Path, default=Path("runs/v7_final"))
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    case = a.case if a.task == "unseen" else a.task if a.task in ("lost", "noisy") else "plain"
    fit, check, scored = splits(a.task)
    data, real = readings(a.task, a.station, fit)
    if case == "plain":
        see, working = (lambda b, rng, shift=None: b), 7   # real readings: no added shortcut, no added noise
    else:
        see, working = functools.partial(observe, ot_bias=None if case == "lost" else 0.3), 6 if case == "lost" else 7
    start = time.time()
    clean, early = windows(data, real, *fit, 2, None, rng), windows(data, real, *check, 2, None, rng)
    old = v6.RepairSystem(clean, early, see, working, rng)
    new = v7.RepairSystem(clean, early, see, working, rng, base=old.v5)
    rival = None if a.task == "unseen" else seven_on_faults(clean, see, working, old.relations, rng)
    seconds, rows = time.time() - start, []

    own = case != "plain"
    shifts = (None,) if a.task == "published" else (None, *FAULTS) if a.task == "sensorfault" else (None, *SHORTCUT_BREAKS, *SENSOR_FAULTS)
    for period, span in scored.items():
        for age in AGES:
            b = windows(data, real, *span, 4 if own else 1, age)
            for shift in shifts:
                x = see(b, rng, shift if shift in SHORTCUT_BREAKS else None)
                if a.task == "sensorfault" and shift:
                    x = broken(x, shift, rng)
                elif shift in SENSOR_FAULTS:
                    x = x.replace(now=sensor_fault(x.now, shift, torch.randint(working, (len(b),), generator=rng), rng))
                r, s = new(x), old(x)
                out = {"version 7": r["v7"], "version 6": s["v6"], "version 5": r["v5"], "no repair": r["before"], "networks of version 7": r["network"],
                       "average of version 5 and networks": r["average"], "iTransformer, sensor hiding": s["network"],
                       "old reading": b.ref[:, -1:].expand_as(b.future), "last value": x.now[:, -1:, -1].expand_as(b.future)}
                if rival:
                    out["iTransformer, fault training"] = v6.average(rival, x)
                count = b.real.sum(1).clamp_min(1)         # hours of the future that were really measured
                error = {k: ((v - b.future).square() * b.real).sum(1) / count for k, v in out.items()}
                rows.append({"task": a.task, "case": case, "station": a.station if a.task == "unseen" else "ETTh1", "seed": a.seed, "period": period,
                             "age": age, "shift": shift or "normal", "windows": len(b), "mse": {k: v.mean().item() for k, v in error.items()},
                             "blocks": {k: [round(q.sum().item(), 4) for q in v.split(48 if own else 192)] for k, v in error.items()}})
    a.out.mkdir(parents=True, exist_ok=True)
    name = f"unseen_{a.station}_{case}_{a.seed}" if a.task == "unseen" else f"{a.task}_{a.seed}"
    (a.out / f"{name}.json").write_text(json.dumps(rows))
    print(name, round(seconds), "s to train", round(time.time() - start), "s in total", flush=True)


if __name__ == "__main__":
    main()
