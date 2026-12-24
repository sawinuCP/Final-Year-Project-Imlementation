"""Summarise saved v4 runs and apply the pass rules in docs/REPAIR_V4_PROTOCOL.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

BREAKS = ("shortcut:sign_flip", "shortcut:inversion", "shortcut:lagged_inversion", "shortcut:proxy_lost")
BLOCK = 96                                                   # scored windows are two hours apart: 192 hours


def summarise(paths):
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    errors = [torch.load(p.with_suffix(".windows.pt")) for p in paths]
    rng, names = np.random.default_rng(0), list(runs[0]["cases"])
    routes = list(runs[0]["cases"]["normal"]["ot_mse"])
    groups = {"normal": ["normal"], "shortcut_breaks": list(BREAKS), "sensor_faults": [c for c in names if c.startswith("fault:")],
              "new_faults": [c for c in names if c.startswith("new:")]}

    def curve(cases, route):
        return np.mean([[e[c][route].float().numpy() for c in cases] for e in errors], axis=(0, 1))

    def change(route, reference, cases):
        """Percent error removed by ``route``; negative means it added error."""
        a, b = curve(cases, route), curve(cases, reference)
        blocks = np.array_split(np.arange(len(a)), max(1, len(a) // BLOCK))
        t, u = (np.array([v[i].sum() for i in blocks]) for v in (a, b))
        pick = rng.integers(0, len(blocks), (4000, len(blocks)))
        draws = 100 * (1 - t[pick].sum(1) / u[pick].sum(1))
        seeds = [100 * (1 - sum(e[c][route].float().mean().item() for c in cases)
                        / sum(e[c][reference].float().mean().item() for c in cases)) for e in errors]
        return {"percent": round(100 * (1 - a.mean() / b.mean()), 1), "ci95": np.percentile(draws, [2.5, 97.5]).round(1).tolist(),
                "per_seed": np.round(seeds, 1).tolist()}

    def average(key, case):
        return round(float(np.mean([r["cases"][case][key] for r in runs])), 4)

    keys = [k for k in runs[0]["cases"][BREAKS[0]] if k not in ("ot_mse", "all_mse")]
    return {"station": runs[0]["station"], "period": runs[0]["period"], "ot_bias": runs[0]["ot_bias"], "windows": runs[0]["windows"],
            "seeds": [r["seed"] for r in runs],
            "ot_mse": {r: {c: round(float(np.mean([j["cases"][c]["ot_mse"][r] for j in runs])), 4) for c in names} for r in routes},
            "group_ot_mse": {r: {g: round(float(curve(c, r).mean()), 4) for g, c in groups.items()} for r in routes},
            "rates": {c: {k: average(k, c) for k in keys if k in runs[0]["cases"][c]} for c in names},
            "change": {g: {ref: change("v4_repair", ref, c) for ref in ("v3_repair", "v4_no_repair", "v4_fault_training", "training_mean")}
                       for g, c in groups.items()},
            "median_ms": {k: round(float(np.median([r["median_ms"][k] for r in runs])), 2) for k in runs[0]["median_ms"]}}


def pass_rules(lost, noisy, added_ms):
    """Rules 1 to 8 of the frozen protocol for one station."""
    a, e = lost["change"], lost["group_ot_mse"]
    warned = float(np.mean([lost["rates"][c]["v4_alarm"] for c in BREAKS]))
    versus = a["shortcut_breaks"]
    return {"1_cut_25_percent": versus["v4_no_repair"]["percent"] >= 25 and versus["v4_no_repair"]["ci95"][0] > 0,
            "2_beats_fault_training": versus["v4_fault_training"]["percent"] > 0 and versus["v4_fault_training"]["ci95"][0] > 0,
            "3_normal_better_than_v3_and_average": a["normal"]["v3_repair"]["percent"] >= 25 and e["v4_repair"]["normal"] < e["training_mean"]["normal"],
            "4_breaks_better_than_average": e["v4_repair"]["shortcut_breaks"] < e["training_mean"]["shortcut_breaks"],
            "5_warns_80_percent": warned >= 0.8 and lost["rates"]["normal"]["v4_alarm"] <= 0.10,
            "6_little_harm_elsewhere": a["normal"]["v4_no_repair"]["percent"] >= -1 and min(
                a[g]["v4_no_repair"]["percent"] for g in ("sensor_faults", "new_faults")) >= -10,
            "7_little_harm_in_easier_case": noisy["change"]["shortcut_breaks"]["v4_no_repair"]["percent"] >= -10,
            "8_adds_under_2ms": None if added_ms is None else added_ms < 2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = summarise(args.runs)
    if args.output:
        args.output.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out["station"], out["period"], "oil sensor", "lost" if out["ot_bias"] is None else "noisy", "| windows", out["windows"], "| seeds", out["seeds"])
    print(f"{'':20s}" + "".join(f"{g:>17s}" for g in out["change"]))
    for r, v in out["group_ot_mse"].items():
        print(f"{r:20s}" + "".join(f"{x:17.3f}" for x in v.values()))
    for g, refs in out["change"].items():
        for ref, v in refs.items():
            print(f"{g:16s} v4 repair vs {ref:18s} {v['percent']:7.1f}%  95% {v['ci95']}  seeds {v['per_seed']}")
    for c, v in out["rates"].items():
        print(f"{c:26s} " + " ".join(f"{k}={x:.2f}" for k, x in v.items()))
    print("median ms", out["median_ms"])


if __name__ == "__main__":
    main()
