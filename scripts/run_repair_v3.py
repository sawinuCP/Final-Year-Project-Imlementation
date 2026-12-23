"""Train and score CausalTSF-Repair v3 and its baselines on the ETTh1 shortcut task.

Development uses --split val. The frozen final run uses --split test once.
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

from src.evaluation.metrics import binary_detection_metrics
from src.repair_v3.guard import AgreementMonitor, hide_one, repair_forecast
from src.repair_v3.model import StateForecaster, state_loss
from src.repair_v3.task import (CUE, SENSOR_FAULTS, SHORTCUT_BREAKS, TARGET, load_windows, observe, sensor_fault)

MODELS = ("plain", "state", "state_no_consistency", "fault_augmentation", "sensor_dropout", "frozen_encoder")
KL, CONSISTENCY = 1e-3, 0.5


observe_task = observe


def training_view(route, x, rng):
    n = len(x)
    none = torch.zeros(n, 7, dtype=torch.bool)
    pick, sensor = torch.rand(n, generator=rng) < 0.5, torch.randint(7, (n,), generator=rng)
    if route == "sensor_dropout":
        return x.masked_fill((hide_one(sensor) & pick[:, None])[:, None], 0.0), none
    if route == "fault_augmentation":
        kind = torch.randint(len(SENSOR_FAULTS), (n,), generator=rng)
        out = x.clone()
        for k, name in enumerate(SENSOR_FAULTS):
            use = pick & (kind == k)
            if use.any():
                out[use] = sensor_fault(x[use], name, sensor[use], rng)
        return out, none
    return x, none


def losses(route, model, x, y, rng):
    """The state model trains on normal and one-sensor-hidden views. It never sees a fault."""
    masked = route.startswith("state")
    if not masked:
        x, hidden = training_view(route, x, rng)

    def one(view_x, view):
        mean, log_var, seen, h = model.encode(view_x, view)
        state = mean + torch.randn(mean.shape, generator=rng) * (0.5 * log_var).exp() if masked else mean
        forecast, _ = model.decode(state, seen, h)
        return forecast, mean, ((forecast - y) ** 2).mean() + (KL * state_loss(mean, log_var) if masked else 0.0)

    if not masked:
        return one(x, hidden)[2]
    none = torch.zeros(len(x), 7, dtype=torch.bool)
    hidden = hide_one(torch.randint(7, (len(x),), generator=rng))
    full, state_full, a = one(x, none)
    part, state_part, b = one(x, hidden)
    total = 0.5 * (a + b)
    if route == "state":
        seen = ~hidden[:, :, None, None]
        total = total + CONSISTENCY * ((state_full.detach() - state_part).square() * seen).mean()
        total = total + CONSISTENCY * 0.2 * (full.detach() - part).square().mean()
    return total


def predict(model, x, hidden=None):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(a, None if hidden is None else h) for a, h in
                          zip(x.split(512), (hidden if hidden is not None else torch.zeros(len(x), 7)).split(512))])


def train(route, data, seed, epochs):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = StateForecaster()
    clean, y, early_x, early_y = data
    if route == "frozen_encoder":        # reconstruct the input first, then freeze the encoder
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(max(1, epochs // 2)):
            for idx in torch.randperm(len(clean), generator=rng).split(128):
                x = observe(clean[idx], rng)
                mean, _, seen, h = model.encode(x)
                loss = (model.decode(mean, seen, h)[1] - x).square().mean()
                opt.zero_grad(); loss.backward(); opt.step()
        for part in (model.embed, model.temporal, model.to_state):
            part.requires_grad_(False)
        for p in (model.position, model.sensor, model.missing):
            p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, keep = float("inf"), None
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(clean), generator=rng).split(128):
            loss = losses(route, model, observe(clean[idx], rng), y[idx], rng)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        schedule.step()
        score = (predict(model, early_x) - early_y).square().mean().item()   # normal validation only
        if score < best:
            best, keep = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(keep)
    return model.eval(), best


def interval_metrics(pred, y, residuals, levels=(0.5, 0.8, 0.9, 0.95)):
    """Residual-based predictive distribution for OT, one per forecast step."""
    e = (y - pred)[..., TARGET]
    cover = {}
    for level in levels:
        width = residuals.abs().quantile(level, 0)
        cover[str(level)] = (e.abs() <= width).float().mean().item()
    q = torch.linspace(0.02, 0.98, 49)
    grid = residuals.quantile(q, 0)[:, None]                                 # [Q, 1, H]
    d = e[None] - grid
    crps = 2 * torch.maximum(q[:, None, None] * d, (q[:, None, None] - 1) * d).mean().item()
    return {"coverage": cover, "ece": sum(abs(cover[str(v)] - v) for v in levels) / len(levels), "crps": crps}


def mse(p, y):
    """Also report both halves of the period and how much the forecast moves."""
    e, half = (p - y).square(), len(y) // 2
    flat = torch.stack((p[..., TARGET].flatten(), y[..., TARGET].flatten()))
    return {"ot": e[..., TARGET].mean().item(), "all": e.mean().item(),
            "ot_first_half": e[:half, :, TARGET].mean().item(), "ot_second_half": e[half:, :, TARGET].mean().item(),
            "ot_correlation": torch.corrcoef(flat)[0, 1].nan_to_num().item(), "ot_variance": flat[0].var().item()}


def latency(plain, state, monitor, x, repeats=60):
    out = {}
    for name, fn in (("forecast", lambda w: plain(w)), ("monitor", monitor.score),
                     ("full_repair", lambda w: repair_forecast(plain, state, monitor, w))):
        times = []
        with torch.no_grad():
            for i in range(repeats + 10):
                w = x[i:i + 1]
                t = time.perf_counter(); fn(w); times.append(1000 * (time.perf_counter() - t))
        out[name] = {"median_ms": sorted(times[10:])[repeats // 2], "p95_ms": sorted(times[10:])[int(repeats * 0.95)]}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--train-stride", type=int, default=2)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--ot-bias", type=float, help="omit for a lost OT sensor")
    args = parser.parse_args()
    global observe
    observe = functools.partial(observe_task, ot_bias=args.ot_bias)
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    clean, y = load_windows("train", args.train_stride)
    vx, vy = load_windows("val")
    half = len(vx) // 2
    rng = torch.Generator().manual_seed(10_000 + args.seed)
    # Validation is split in time: model choice, then calibration, each separated by a full window.
    pick, cal = slice(0, half // 2, 4), slice(half // 2 + 192, half, 2)
    if args.split == "test":                       # the later half is free for calibration once the design is frozen
        cal = slice(half // 2 + 192, len(vx), 4)
        sx, sy = load_windows("test", 2)
    else:
        sx, sy = vx[half + 192::2], vy[half + 192::2]
    early_x, early_y = observe(vx[pick], rng), vy[pick]
    cal_x, cal_y = observe(vx[cal], rng), vy[cal]
    monitor = AgreementMonitor().fit(observe(clean, rng)).calibrate(cal_x)

    models, chosen = {}, {}
    for route in args.models:
        start = time.time()
        models[route], chosen[route] = train(route, (clean, y, early_x, early_y), args.seed, args.epochs)
        print(route, "early MSE", round(chosen[route], 4), "seconds", round(time.time() - start, 1), flush=True)
        if args.checkpoints:
            args.checkpoints.mkdir(parents=True, exist_ok=True)
            torch.save(models[route].state_dict(), args.checkpoints / f"{route}.pt")

    cases = {"normal": (observe(sx, rng), torch.full((len(sx),), -1))}
    for s in SHORTCUT_BREAKS:
        cases[f"shortcut:{s}"] = (observe(sx, rng, s), torch.full((len(sx),), CUE))
    for s in SENSOR_FAULTS:
        working = 6 if args.ot_bias is None else 7        # a lost OT sensor cannot break again
        sensor = torch.randint(working, (len(sx),), generator=rng)
        cases[f"fault:{s}"] = (sensor_fault(observe(sx, rng), s, sensor, rng), sensor)

    plain, state = models["plain"], models["state"]
    base_res = (cal_y - predict(plain, cal_x))[..., TARGET]
    per_sensor_res = [(cal_y - predict(state, cal_x, hide_one(torch.full((len(cal_x),), k))))[..., TARGET] for k in range(7)]
    normal_score, results, windows = monitor.score(cases["normal"][0]), {}, {}
    for name, (x, sensor) in cases.items():
        score, suspect = monitor.score(x), monitor.suspect(x)
        alarm = score > monitor.limit
        before = predict(plain, x)

        def guarded(which, model=state):
            return torch.where(alarm[:, None, None], predict(model, x, hide_one(which)), before)

        after = guarded(suspect)
        routes = {"self_repair": after, "no_repair": before,
                  "random_suspect": guarded(torch.randint(7, (len(x),), generator=rng)),
                  "perfect_finder": before if name == "normal" else predict(state, x, hide_one(sensor)),
                  "state_model_alone": predict(state, x),
                  "training_mean": torch.zeros_like(sy)}
        routes.update({r: predict(models[r], x) for r in ("fault_augmentation", "sensor_dropout", "frozen_encoder") if r in models})
        if "state_no_consistency" in models:
            routes["repair_no_consistency"] = guarded(suspect, models["state_no_consistency"])
        windows[name] = {r: (p - sy)[..., TARGET].square().mean(1).half() for r, p in routes.items()}
        entry = {"mse": {r: mse(p, sy) for r, p in routes.items()}, "alarm_rate": alarm.float().mean().item()}
        if name != "normal":
            labels = [0] * len(normal_score) + [1] * len(x)
            entry["auroc"] = binary_detection_metrics(labels, normal_score.tolist() + score.tolist())["auroc"]
            entry["right_sensor_rate"] = (suspect == sensor).float().mean().item()
        parts = []                                 # repaired windows use calibration errors for the same hidden sensor
        for k in range(-1, 7):
            use = ~alarm if k < 0 else alarm & (suspect == k)
            if use.any():
                parts.append((int(use.sum()), interval_metrics(after[use], sy[use], base_res if k < 0 else per_sensor_res[k])))
        n = sum(c for c, _ in parts)
        cover = {v: sum(c * m["coverage"][v] for c, m in parts) / n for v in parts[0][1]["coverage"]}
        entry["uncertainty_after"] = {"coverage": cover, "ece": sum(abs(cover[v] - float(v)) for v in cover) / len(cover),
                                      "crps": sum(c * m["crps"] for c, m in parts) / n}
        entry["uncertainty_before"] = interval_metrics(before, sy, base_res)
        results[name] = entry
    output = {"split": args.split, "seed": args.seed, "ot_bias": args.ot_bias, "epochs": args.epochs, "train_stride": args.train_stride,
              "scored_windows": len(sx), "early_validation_mse": chosen, "cases": results,
              "parameters": sum(p.numel() for m in (plain, state) for p in m.parameters()),
              "latency_cpu_batch1": latency(plain, state, monitor, cases["shortcut:inversion"][0])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=1), encoding="utf-8")
    torch.save(windows, args.output.with_suffix(".windows.pt"))
    if args.checkpoints:
        torch.save(monitor.__dict__, args.checkpoints / "monitor.pt")
        torch.save({"base": base_res, "per_sensor": per_sensor_res}, args.checkpoints / "calibration.pt")


if __name__ == "__main__":
    main()
