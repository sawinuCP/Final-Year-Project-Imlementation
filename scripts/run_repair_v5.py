"""Train repair v5 and every baseline once, then score them on one period.

Every method gets the same readings, including the trusted days. The reserved periods
(station2 "later" and the "final" year of the air stations) need --final.
"""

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
from src.repair_v5.baselines import FadedMemory, train_network
from src.repair_v5.data import is_air, load
from src.repair_v5.system import RepairSystem, observe

AGES = (14, 45, 90)
BLOCK = 48                                                # windows, four hours apart: errors are kept per 192 hours for the intervals


def per_block(values):
    return [round(v.sum().item(), 4) for v in values.split(BLOCK)]


def reserved(station, period):
    return period == "final" or (station, period) == ("station2", "later")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("station"), p.add_argument("case", choices=("lost", "noisy"))
    p.add_argument("seed", type=int), p.add_argument("periods", nargs="+")
    p.add_argument("--out", type=Path, default=Path("runs/v5_dev/runs"))
    p.add_argument("--final", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if not a.final and any(reserved(a.station, q) for q in a.periods):
        p.error("this period is reserved for the final test")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    see, working = functools.partial(observe, ot_bias=None if a.case == "lost" else 0.3), 6 if a.case == "lost" else 7
    start = time.time()
    clean, val = load(a.station, "train", 3 if is_air(a.station) else 2, None, rng), load(a.station, "val", 1, None, rng)
    cut = len(val) // 4
    early, normal = val[torch.arange(0, cut, 2)], val[torch.arange(cut + 192, len(val), 4)]
    system = RepairSystem(clean, early, see, working, rng, level=0.0)
    system.finder.calibrate(see(normal, rng))
    faded = FadedMemory(see(clean, rng))
    nets = {k: train_network(clean, early, see, working, rng, k == "fault_training") for k in ("network", "fault_training")}
    seconds, rows = time.time() - start, []
    for period in a.periods:
        for age in AGES:
            b = load(a.station, period, 4, age)
            for shift in (None, *SHORTCUT_BREAKS, *SENSOR_FAULTS):
                x, sensor = see(b, rng, shift if shift in SHORTCUT_BREAKS else None), torch.zeros(len(b), dtype=torch.long)
                if shift in SENSOR_FAULTS:
                    sensor = torch.randint(working, (len(b),), generator=rng)
                    x = x.replace(now=sensor_fault(x.now, shift, sensor, rng))
                r, plain = system(x), system(x, check=False)
                with torch.no_grad():
                    forecasts = {
                        "constant": torch.zeros_like(b.future), "old_reading": b.ref[:, -1:].expand_as(b.future), "faded_memory": faded(x),
                        **{k: net(x) for k, net in nets.items()},
                        "no_repair": r["before"], "average_all": r["options"].mean(1), "median_all": r["options"].median(1).values,
                        "v5_hard": r["hard"], "v5_no_check": plain["soft"], "v5": r["soft"],
                        "perfect_finder": r["options"][torch.arange(len(b)), sensor + 1] if shift else r["before"]}
                errors = {k: ((v - b.future).square() * b.real).sum(1) for k, v in forecasts.items()}
                rows.append({
                    "blocks": {k: per_block(v) for k, v in errors.items()}, "counts": per_block(b.real.sum(1)),
                    "station": a.station, "case": a.case, "seed": a.seed, "period": period, "age": age, "shift": shift or "normal",
                    "windows": len(b), "mse": {k: (v.sum() / b.real.sum()).item() for k, v in errors.items()},
                    "warned": r["alarm"].float().mean().item(), "repaired": r["repaired"].float().mean().item(),
                    "right": (r["suspect"] == sensor).float().mean().item()})
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.station}_{a.case}_{a.seed}_{'-'.join(a.periods)}.json"
    path.write_text(json.dumps({"train_seconds": seconds, "rows": rows}))
    print(path, round(seconds), "s to train")


if __name__ == "__main__":
    main()
