"""Train and score CausalTSF-Repair v4 against v3 and simple baselines.

Development: --period dev (the ETTh1 test period, which v3 has already used).
Final test, once: --station station1 --period later, and --station station2 --period test.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import scripts.run_repair_v3 as v3
from src.repair_v3.guard import AgreementMonitor, hide_one, repair_forecast as repair_v3
from src.repair_v3.task import CUE, SENSOR_FAULTS, SHORTCUT_BREAKS, TARGET, observe as observe_task, sensor_fault
from src.repair_v4.data import load_windows
from src.repair_v4.system import Finder, repair_forecast, train_forecaster

NEW_FAULTS = ("delay", "clipped", "half_size")            # never used to train any model or finder


def new_fault(x, kind, sensor):
    x, i = x.clone(), torch.arange(len(x))
    s = x[i, :, sensor]
    middle = s.mean(1, keepdim=True)
    if kind == "delay":
        s = torch.cat([s[:, :1].expand(-1, 8), s[:, :-8]], 1)
    elif kind == "clipped":
        s = torch.minimum(s, middle)
    else:
        s = middle + 0.5 * (s - middle)
    x[i, :, sensor] = s
    return x


def timing(fn, x, repeats=200):
    times = []
    for i in range(repeats + 20):
        w = x[i % len(x)][None]
        t = time.perf_counter(); fn(w); times.append(1000 * (time.perf_counter() - t))
    return sorted(times[20:])[repeats // 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--station", choices=("station1", "station2"), default="station1")
    parser.add_argument("--period", choices=("dev", "check", "test", "later"), default="dev")
    parser.add_argument("--ot-bias", type=float, help="omit for a lost oil temperature sensor")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    if args.period == "dev" and args.station != "station1":
        raise SystemExit("The dev period is only for station1")
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(20_000 + args.seed)
    observe = functools.partial(observe_task, ot_bias=args.ot_bias)
    working = 6 if args.ot_bias is None else 7
    clean, y = load_windows(args.station, "train", 1)
    vx, vy = load_windows(args.station, "val", 1)
    quarter = len(vx) // 4
    early, early_y, cal, cal_y = vx[:quarter:2], vy[:quarter:2], vx[quarter + 192::4], vy[quarter + 192::4]
    if args.period == "check":                            # software check only, on validation data
        sx, sy = vx[quarter + 192::8], vy[quarter + 192::8]
    else:
        sx, sy = load_windows(args.station, "test" if args.period == "dev" else args.period, 2)

    start = time.time()
    models = {r: train_forecaster(r, clean[::2], y[::2], early, early_y, observe, working, args.seed)
              for r in ("ordinary", "hidden", "fault_training")}
    cal_x = observe(cal, rng)
    finder = Finder(clean, early, observe, working, rng).calibrate(cal_x)
    v3.observe = observe
    old_data = (clean[::2], y[::2], observe(early, rng), early_y)
    old = {r: v3.train(r, old_data, args.seed, 12)[0] for r in ("plain", "state", "fault_augmentation")}
    monitor = AgreementMonitor().fit(observe(clean[::2], rng)).calibrate(cal_x)
    print(args.station, args.period, args.ot_bias, args.seed, "trained in", round(time.time() - start), "s", flush=True)

    none = torch.full((len(sx),), -1)
    cases = {"normal": (observe(sx, rng), none)}
    for k in SHORTCUT_BREAKS:
        cases[f"shortcut:{k}"] = (observe(sx, rng, k), torch.full((len(sx),), CUE))
    for k in SENSOR_FAULTS + NEW_FAULTS:
        sensor = torch.randint(working, (len(sx),), generator=rng)
        x = observe(sx, rng)
        cases[("new:" if k in NEW_FAULTS else "fault:") + k] = (new_fault(x, k, sensor) if k in NEW_FAULTS
                                                                else sensor_fault(x, k, sensor, rng), sensor)

    predict = v3.predict
    base_res = (cal_y - predict(models["ordinary"], cal_x))[..., TARGET]
    hid_res = [(cal_y - predict(models["hidden"], cal_x, hide_one(torch.full((len(cal_x),), k))))[..., TARGET] for k in range(7)]
    results, windows = {}, {}
    for name, (x, sensor) in cases.items():
        r = repair_forecast(models["ordinary"], models["hidden"], finder, x)
        o = repair_v3(old["plain"], old["state"], monitor, x)
        guess = torch.randint(working, (len(x),), generator=rng)
        routes = {"v4_repair": r["after"], "v4_no_repair": r["before"], "v4_fault_training": predict(models["fault_training"], x),
                  "v4_always_repair": predict(models["hidden"], x, hide_one(r["suspect"])),
                  "v4_random_suspect": torch.where(r["repaired"][:, None, None], predict(models["hidden"], x, hide_one(guess)), r["before"]),
                  "v4_perfect_finder": r["before"] if name == "normal" else predict(models["hidden"], x, hide_one(sensor)),
                  "v3_repair": o["after"], "v3_no_repair": o["before"], "v3_fault_training": predict(old["fault_augmentation"], x),
                  "training_mean": torch.zeros_like(sy)}
        windows[name] = {k: (p - sy)[..., TARGET].square().mean(1).half() for k, p in routes.items()}
        entry = {"ot_mse": {k: v.float().mean().item() for k, v in windows[name].items()},
                 "all_mse": {k: (p - sy).square().mean().item() for k, p in routes.items()},
                 "v4_alarm": r["alarm"].float().mean().item(), "v4_repaired": r["repaired"].float().mean().item(),
                 "v3_alarm": o["alarm"].float().mean().item()}
        if name != "normal":
            entry.update(v4_top_suspect_right=(r["suspect"] == sensor).float().mean().item(),
                         v4_repaired_right=((r["suspect"] == sensor) & r["repaired"]).float().mean().item(),
                         v3_repaired_right=((o["suspect"] == sensor) & o["alarm"]).float().mean().item())
        parts = []
        for k in range(-1, 7):
            use = ~r["repaired"] if k < 0 else r["repaired"] & (r["suspect"] == k)
            if use.any():
                parts.append((int(use.sum()), v3.interval_metrics(r["after"][use], sy[use], base_res if k < 0 else hid_res[k])))
        n = sum(c for c, _ in parts)
        entry["coverage90_after"] = sum(c * m["coverage"]["0.9"] for c, m in parts) / n
        entry["crps_after"] = sum(c * m["crps"] for c, m in parts) / n
        before = v3.interval_metrics(r["before"], sy, base_res)
        entry["coverage90_before"], entry["crps_before"] = before["coverage"]["0.9"], before["crps"]
        results[name] = entry

    sample = cases["shortcut:inversion"][0]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)                              # one small window at a time runs fastest on one core
    with torch.inference_mode():
        ordinary = torch.jit.freeze(torch.jit.trace(models["ordinary"], (sample[:1],), check_trace=False))
        hidden = torch.jit.freeze(torch.jit.trace(models["hidden"], (sample[:1], hide_one(torch.zeros(1, dtype=torch.long))), check_trace=False))
        speed = {"ordinary": timing(ordinary, sample), "finder": timing(finder.probabilities, sample),
                 "v4_full": timing(lambda w: repair_forecast(ordinary, hidden, finder, w), sample),
                 "v3_ordinary": timing(old["plain"], sample),
                 "v3_full": timing(lambda w: repair_v3(old["plain"], old["state"], monitor, w), sample)}
    torch.set_num_threads(threads)
    output = {"station": args.station, "period": args.period, "ot_bias": args.ot_bias, "seed": args.seed, "windows": len(sx),
              "alarm_limit": finder.alarm_limit, "temperature": finder.temperature, "median_ms": speed, "cases": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=1), encoding="utf-8")
    torch.save(windows, args.output.with_suffix(".windows.pt"))
    if args.checkpoints:
        args.checkpoints.mkdir(parents=True, exist_ok=True)
        for k in ("ordinary", "hidden"):
            torch.save(models[k].state_dict(), args.checkpoints / f"{k}.pt")
        torch.save(finder, args.checkpoints / "finder.pt")


if __name__ == "__main__":
    main()
