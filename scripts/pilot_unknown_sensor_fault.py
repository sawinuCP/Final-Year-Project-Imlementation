"""Option A headroom pilot: one unknown sensor in each seven-sensor group is faulty.

Rules are fixed in docs/OPTION_A_PILOT_PROTOCOL.md. Only the training and
validation rows are read from disk, so the test period cannot be scored.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

STEPS, SENSORS, GROUPS = 12, 7, 10
FAULTS = ("outage", "stuck", "offset", "drift", "noise", "spike")
SIMPLE = ("full", "always_neighbour", "sensor_dropout", "fault_augmentation", "median_of_masks")
ROOT = Path(__file__).resolve().parents[1]
DATA = {"PEMS-BAY": ("PEMS-BAY.csv", "distances_bay_2017.csv", "400069"),
        "METR-LA": ("METR-LA.csv", "distances_la_2012.csv", "773869")}


def choose_groups(raw, ids, graph, train_end, explored_target, seed=2026):
    """Seeded, disjoint target + six-nearest groups, using training missingness only."""
    missing = np.mean(~(raw[:train_end] > 0), axis=0)
    index = {s: i for i, s in enumerate(ids)}
    edges = graph[(graph["from"] != graph["to"]) & (graph["cost"] > 0)].sort_values("cost", kind="stable")
    near = {s: list(dict.fromkeys(d["to"])) for s, d in edges.groupby("from")}
    allowed = {s for s in ids if missing[index[s]] <= 0.15}

    def group(target, used):
        members = [s for s in near.get(target, []) if s in allowed and s not in used and s != target][:SENSORS - 1]
        return [target] + members if len(members) == SENSORS - 1 else None

    used = set(group(explored_target, set()) or [explored_target])  # exclude what was already explored
    groups = []
    for target in np.random.default_rng(seed).permutation(ids):
        if len(groups) == GROUPS:
            break
        if target in used or target not in allowed or missing[index[target]] > 0.10:
            continue
        members = group(target, used)
        if members:
            groups.append(members)
            used.update(members)
    return groups


def windows(values, observed, first, last, stride=1):
    starts = np.arange(first + STEPS, last - STEPS + 1, stride)
    past = starts[:, None] + np.arange(-STEPS, 0)
    future = starts[:, None] + np.arange(STEPS)
    return tuple(torch.tensor(a, dtype=torch.float32) for a in (values[past], values[future], observed[future]))


def inject(x, kind, sensor, std, rng):
    """x is [G,B,T,S], sensor is [G,B], std is [G,S] in mph. Changes input history only."""
    x = x.clone()
    g, b = torch.meshgrid(torch.arange(x.shape[0]), torch.arange(x.shape[1]), indexing="ij")
    s = x[g, b, :, sensor].clone()
    unit = (1 / std[g, sensor])[..., None]
    if kind == "outage":
        s[:] = 0
    elif kind == "stuck":
        s[:] = s[..., :1].clone()
    elif kind == "offset":
        s += 10 * unit
    elif kind == "drift":
        s += 15 * unit * torch.linspace(0, 1, STEPS)
    elif kind == "noise":
        s += 8 * unit * torch.randn(s.shape, generator=rng)
    elif kind == "spike":
        at = torch.randint(STEPS - 4, STEPS, sensor.shape, generator=rng)
        s[g, b, at] -= 30 * unit[..., 0]
    else:
        raise ValueError(kind)
    x[g, b, :, sensor] = s
    return x


class GroupMLP(torch.nn.Module):
    """One independent MLP per group, trained together for speed."""

    def __init__(self, groups, hidden=128):
        super().__init__()
        sizes = [STEPS * SENSORS + SENSORS, hidden, hidden, STEPS * SENSORS]
        self.w = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(groups, a, b) * (2 / a) ** 0.5)
                                         for a, b in zip(sizes, sizes[1:])])
        self.b = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(groups, 1, b)) for b in sizes[1:]])

    def forward(self, x, mask):
        h = torch.cat((x.flatten(2), mask), -1)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            h = torch.baddbmm(b, h, w)
            if i < len(self.w) - 1:
                h = torch.relu(h)
        return h.unflatten(-1, (STEPS, SENSORS))


def hide(x, sensor):
    mask = torch.nn.functional.one_hot(sensor, SENSORS).float()
    return x * (1 - mask[:, :, None, :]), mask


def corrupt(route, x, std, rng):
    """Training-time view for each route; half of the windows stay clean."""
    none = torch.zeros(x.shape[0], x.shape[1], SENSORS)
    if route == "full":
        return x, none
    sensor = torch.randint(SENSORS, x.shape[:2], generator=rng)
    pick = torch.rand(x.shape[:2], generator=rng) < 0.5
    if route == "fault_augmentation":
        kind = torch.randint(len(FAULTS), x.shape[:2], generator=rng)
        out = x.clone()
        for k, name in enumerate(FAULTS):
            use = pick & (kind == k)
            out = torch.where(use[..., None, None], inject(x, name, sensor, std, rng), out)
        return out, none
    hidden, mask = hide(x, sensor)
    x = torch.where(pick[..., None, None], hidden, x)
    return x, (mask * pick[..., None] if route == "masked" else none)


def per_group_mse(pred, y, seen):
    return ((pred - y) ** 2 * seen).sum((1, 2, 3)) / seen.sum((1, 2, 3))


def batches(tensor, size=1024):
    return tensor.split(size, dim=1)


def predict(model, x, mask=None):
    mask = torch.zeros(x.shape[0], x.shape[1], SENSORS) if mask is None else mask
    with torch.no_grad():
        return torch.cat([model(a, m) for a, m in zip(batches(x), batches(mask))], 1)


def fit(route, train, early, std, seed, epochs):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1)
    x, y, seen = train
    groups = x.shape[0]
    model = GroupMLP(groups)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ex, em = corrupt(route, early[0], std, torch.Generator().manual_seed(7))
    best = torch.full((groups,), float("inf"))
    keep = [p.detach().clone() for p in model.parameters()]
    for _ in range(epochs):
        for idx in torch.randperm(x.shape[1], generator=rng).split(256):
            bx, bm = corrupt(route, x[:, idx], std, rng)
            loss = per_group_mse(model(bx, bm), y[:, idx], seen[:, idx]).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        score = per_group_mse(predict(model, ex, em), early[1], early[2])
        better = score < best
        best = torch.where(better, score, best)
        for saved, p in zip(keep, model.parameters()):
            saved[better] = p.detach()[better]
    with torch.no_grad():
        for saved, p in zip(keep, model.parameters()):
            p.copy_(saved)
    return model


class Finder:
    """Exploratory: ridge reconstruction of each sensor from the other six."""

    def __init__(self, train_x, early_x):
        self.models = [[Ridge(alpha=100).fit(self._others(x, j), x[:, :, j]) for j in range(SENSORS)]
                       for x in train_x.numpy()]
        clean = self._residual(early_x)
        self.scale = np.median(clean, axis=1, keepdims=True) + 1e-6
        self.limit = np.quantile((clean / self.scale).max(-1), 0.95, axis=1)[:, None]

    @staticmethod
    def _others(x, j):
        return np.delete(x, j, axis=2).reshape(len(x), -1)

    def _residual(self, x):
        return np.stack([np.stack([((m.predict(self._others(g, j)) - g[:, :, j]) ** 2).mean(1)
                                   for j, m in enumerate(ms)], 1) for g, ms in zip(x.numpy(), self.models)])

    def __call__(self, x):
        score = self._residual(x) / self.scale
        return torch.tensor(score.argmax(-1)), torch.tensor(score.max(-1) > self.limit)


def run(name, seeds, epochs, train_stride):
    csv, distances, explored = DATA[name]
    folder = ROOT / "data/raw"
    with (folder / csv).open("rb") as stream:
        rows = sum(block.count(b"\n") for block in iter(lambda: stream.read(1 << 20), b"")) - 1
    train_end, val_end = int(rows * 0.7), int(rows * 0.8)
    frame = pd.read_csv(folder / csv, nrows=val_end)  # test rows are never parsed
    ids = [str(c) for c in frame.columns[1:]]
    raw = frame.iloc[:, 1:].to_numpy(float)
    names = ["from", "to", "cost"]
    graph = pd.read_csv(folder / distances, dtype={"from": str, "to": str},
                        **({"header": None, "names": names} if name == "PEMS-BAY" else {}))
    groups = choose_groups(raw, ids, graph, train_end, explored)
    middle = train_end + (val_end - train_end) // 2
    pieces, stds = {"train": [], "early": [], "later": []}, []
    for members in groups:
        r = raw[:, [ids.index(s) for s in members]]
        seen = r > 0
        valid = np.where(seen, r, np.nan)
        mean, std = np.nanmean(valid[:train_end], 0), np.nanstd(valid[:train_end], 0)
        z = np.nan_to_num((pd.DataFrame(valid).ffill().to_numpy() - mean) / std)
        stds.append(std)
        for part, first, last, stride in (("train", 0, train_end, train_stride), ("early", train_end, middle, 2),
                                          ("later", middle + 2 * STEPS, val_end, 1)):
            pieces[part].append(windows(z, seen, first, last, stride))
    train, early, later = (tuple(torch.stack(t) for t in zip(*pieces[p])) for p in ("train", "early", "later"))
    std = torch.tensor(np.stack(stds), dtype=torch.float32)
    finder = Finder(train[0][:, ::2], early[0])
    x, y, seen = later
    count = x.shape[:2]
    records = []
    for seed in seeds:
        models = {r: fit(r, train, early, std, seed, epochs)
                  for r in ("full", "sensor_dropout", "fault_augmentation", "masked")}
        rng = torch.Generator().manual_seed(1000 + seed)
        for case in ("clean",) + FAULTS:
            sensor = torch.randint(SENSORS, count, generator=rng)
            q = x if case == "clean" else inject(x, case, sensor, std, rng)
            masks = torch.stack([predict(models["masked"], *hide(q, torch.full(count, k))) for k in range(SENSORS)])
            full = predict(models["full"], q)
            suspect, alarm = finder(q)
            g, b = torch.meshgrid(torch.arange(count[0]), torch.arange(count[1]), indexing="ij")
            routes = {"full": full,
                      "always_neighbour": torch.stack([masks[k][..., k] for k in range(SENSORS)], -1),
                      "sensor_dropout": predict(models["sensor_dropout"], q),
                      "fault_augmentation": predict(models["fault_augmentation"], q),
                      "median_of_masks": masks.median(0).values,
                      "perfect_finder": full if case == "clean" else masks[sensor, g, b],
                      "ridge_find_and_hide": torch.where(alarm[..., None, None], masks[suspect, g, b], full)}
            scores = {r: per_group_mse(p, y, seen) for r, p in routes.items()}
            for i, members in enumerate(groups):
                records.append({"dataset": name, "group": i, "target": members[0], "seed": seed, "case": case,
                                "alarm_rate": float(alarm[i].float().mean()),
                                "right_sensor_rate": None if case == "clean" else float((suspect == sensor)[i].float().mean()),
                                **{r: float(s[i]) for r, s in scores.items()}})
    return groups, {"train_windows": train[0].shape[1], "later_windows": count[1], "rows_read": val_end}, records


def summarise(records):
    d = pd.DataFrame(records)
    routes = list(SIMPLE) + ["perfect_finder", "ridge_find_and_hide"]
    fault = d[d.case != "clean"].groupby("group")[routes + ["alarm_rate", "right_sensor_rate"]].mean()
    best = fault[list(SIMPLE)].min(axis=1)
    gain = 100 * (1 - fault["perfect_finder"] / best)
    return {"clean_mean": d[d.case == "clean"][routes + ["alarm_rate"]].mean().to_dict(),
            "fault_mean": fault.mean().to_dict(),
            "by_case": d.groupby("case")[routes + ["alarm_rate", "right_sensor_rate"]].mean().to_dict("index"),
            "best_simple_route": fault[list(SIMPLE)].idxmin(axis=1).to_dict(),
            "gain_percent": gain.to_dict(), "groups_with_10_percent": int((gain >= 10).sum()),
            "groups": len(gain), "passes": bool((gain >= 10).sum() > len(gain) / 2 and len(gain) == GROUPS)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATA, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--train-stride", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    groups, info, records = run(args.dataset, args.seeds, args.epochs, args.train_stride)
    summary = summarise(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"dataset": args.dataset, "split": "later validation; test rows not read",
                                       "seeds": args.seeds, "epochs": args.epochs, "train_stride": args.train_stride,
                                       **info, "groups": groups, "summary": summary, "records": records}, indent=1),
                           encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
