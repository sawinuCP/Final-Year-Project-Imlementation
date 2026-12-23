"""Generate a transparent synthetic positive control for sensor-loss research.

OT measures a seasonal, slowly varying state. HULL and MUFL measure the same
state independently with persistent sensor bias and noise. Other channels are
nuisance measurements. No future value is used to build an input feature.
The process is a sensor-fault benchmark, not evidence of causal discovery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def ar_noise(rng, length, retention, innovation):
    out = np.empty(length, dtype=np.float64)
    out[0] = rng.normal(scale=innovation / np.sqrt(1 - retention**2))
    for i in range(1, length):
        out[i] = retention * out[i - 1] + rng.normal(scale=innovation)
    return out


def generate(length=17_420, seed=2026):
    if length < 14_400:
        raise ValueError("Need at least the standard 12/4/4-month hourly split")
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    state = (1.1 * np.sin(2 * np.pi * t / 24)
             + 0.45 * np.sin(2 * np.pi * t / 168)
             + ar_noise(rng, length, 0.995, 0.045))
    ot = state + rng.normal(0, 0.05, length)
    hull = state + ar_noise(rng, length, 0.97, 0.10) + rng.normal(0, 0.25, length)
    mufl = 0.8 * state + ar_noise(rng, length, 0.95, 0.12) + rng.normal(0, 0.30, length)
    nuisance = ar_noise(rng, length, 0.90, 0.20)
    data = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=length, freq="h"),
        "HUFL": state + rng.normal(0, 0.4, length),
        "HULL": hull,
        "MUFL": mufl,
        "MULL": nuisance + rng.normal(0, 0.15, length),
        "LUFL": np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.3, length),
        "LULL": ar_noise(rng, length, 0.8, 0.3),
        "OT": ot,
    })
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/raw/redundant_sensor_control.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("runs/redundant_sensor_control_manifest.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generate().to_csv(args.output, index=False)
    manifest = {"dataset": "RedundantSensorControl", "seed": 2026, "rows": 17_420,
                "source": "scripts/generate_redundant_sensor_control.py",
                "data_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "mechanism": "OT and independent noisy sensors share a seasonal slow state; no future target enters inputs",
                "scope": "synthetic positive control, not real-world causal validation"}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
