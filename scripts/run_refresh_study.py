"""Error of the frozen version 5 on ETTh1 for trusted weeks of different ages (docs/REFRESH_STUDY_PLAN.md)."""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.repair_v3.task import SENSOR_FAULTS, SHORTCUT_BREAKS, sensor_fault
from src.repair_v5.baselines import FadedMemory
from src.repair_v5.data import load
from src.repair_v5.system import RepairSystem, observe

AGES = (7, 10, 14, 21, 30, 45, 60, 75, 90)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=("lost", "noisy")), p.add_argument("seed", type=int)
    p.add_argument("--out", type=Path, default=Path("runs/refresh"))
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    see, working = functools.partial(observe, ot_bias=None if a.case == "lost" else 0.3), 6 if a.case == "lost" else 7
    start = time.time()
    clean, val = load("station1", "train", 2, None, rng), load("station1", "val", 1, None, rng)
    system = RepairSystem(clean, val[torch.arange(0, len(val) // 4, 2)], see, working, rng, level=0.0)
    cut = len(val) // 4
    system.finder.calibrate(see(val[torch.arange(cut + 192, len(val), 4)], rng))        # only for the warning light
    faded, rows, trained = FadedMemory(see(clean, rng)), [], time.time() - start
    for period in ("test", "later"):
        for age in AGES:
            b = load("station1", period, 4, age)
            for n, shift in enumerate((None, *SHORTCUT_BREAKS, *SENSOR_FAULTS)):
                same = torch.Generator().manual_seed(1000 * a.seed + n)             # the same damage at every age
                x = see(b, same, shift if shift in SHORTCUT_BREAKS else None)
                if shift in SENSOR_FAULTS:
                    x = x.replace(now=sensor_fault(x.now, shift, torch.randint(working, (len(b),), generator=same), same))
                r = system(x)
                forecasts = {"version 5": r["soft"], "no repair": r["before"], "faded memory": faded(x),
                             "old reading": b.ref[:, -1:].expand_as(b.future)}
                blocks = {k: [round(q.sum().item(), 4) for q in (v - b.future).square().mean(1).split(96)] for k, v in forecasts.items()}
                rows.append({"case": a.case, "seed": a.seed, "period": period, "age": age, "shift": shift or "normal",
                             "windows": len(b), "blocks": blocks})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.case}_{a.seed}.json").write_text(json.dumps(rows))
    print(a.case, a.seed, round(trained), "s to train", round(time.time() - start), "s in total", flush=True)


if __name__ == "__main__":
    main()
