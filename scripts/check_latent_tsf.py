"""Does our rebuild of LatentTSF come close to the paper's ETTh1 numbers? 720 hours in, 96 out, all seven sensors.

Paper, Table 7, original / with LatentTSF: DLinear 0.375 / 0.366, PatchTST 0.372 / 0.370, iTransformer 0.397 / 0.392.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.latent_tsf.model import HORIZON, KINDS, LatentTSF, Plain, fit, train_coder

SPLIT = {"train": (0, 8640), "val": (8640, 11520), "test": (11520, 14400)}               # hours to forecast


def main():
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int), p.add_argument("--hours", type=int, default=720), p.add_argument("--kinds", nargs="+", default=list(KINDS))
    p.add_argument("--no-test", action="store_true", help="print validation errors only")
    p.add_argument("--out", type=Path, default=Path("runs/latent_tsf")), p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    rng, start, hours = torch.Generator().manual_seed(a.seed), time.time(), a.hours
    frame = pd.read_csv("data/raw/ETTh1.csv")
    raw, when = frame.iloc[:, 1:].to_numpy(np.float32), pd.to_datetime(frame.date).dt
    past = raw[:8640]
    data = torch.tensor((raw - past.mean(0)) / past.std(0))
    marks = torch.tensor(np.stack([when.hour / 23, when.dayofweek / 6, (when.day - 1) / 30, (when.dayofyear - 1) / 365], 1) - 0.5, dtype=torch.float32)

    def origins(name):                                                                       # first forecast hour of every window
        a0, b0 = SPLIT[name]
        return torch.arange(max(a0, hours), b0 - HORIZON + 1)

    def get(at):
        back, ahead = at[:, None] + torch.arange(-hours, 0), at[:, None] + torch.arange(HORIZON)
        return data[back], data[ahead], marks[back], None

    @torch.no_grad()
    def errors(net, name):
        net.eval()
        out = []
        for at in origins(name).split(256):
            x, y, m, _ = get(at)
            out.append((net(x, m) - y).square().mean(1))
        return torch.cat(out)                                                                # [windows, sensors]

    coder, quality, epochs = train_coder(data[:8640], data[8640:11520], rng)
    print("autoencoder", round(quality, 4), epochs, "epochs", round(time.time() - start), "s", flush=True)
    first, rows = origins("train"), []
    for kind in a.kinds:
        for name, net in (("original", Plain(kind, hours, 4)), ("LatentTSF", LatentTSF(kind, hours, coder, 4))):
            net, best, epochs = fit(net, lambda i: get(first[i]), len(first), lambda n: errors(n, "val").mean().item(), rng)
            row = {"kind": kind, "name": name, "seed": a.seed, "hours": hours, "val": best, "epochs": epochs}
            if not a.no_test:
                e = errors(net, "test")
                row |= {"test all sensors": e.mean().item(), "test oil": e[:, -1].mean().item(), "blocks": [round(v.sum().item(), 4) for v in e[:, -1].split(192)]}
            rows.append(row)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items() if k != "blocks"}, round(time.time() - start), "s", flush=True)
    if not a.no_test:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / f"paper{hours}_{a.seed}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
