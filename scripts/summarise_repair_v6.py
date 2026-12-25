"""Tables for docs/REPAIR_V6_RESULT.md.

Usage: python scripts/summarise_repair_v6.py "runs/v6_final/*.json" [output.json]
Errors are averaged over seeds and the three ages of the trusted week. Intervals resample 384-hour stretches of
time for our own task and 16-day stretches for the others (two stored blocks in both cases).
"""

from __future__ import annotations

import collections
import glob
import json
import sys

import numpy as np

BASE = "version 6"
BREAKS = ("sign_flip", "inversion", "lagged_inversion", "proxy_lost")


def draws(rows, method, count=2000):
    errors = np.array([r["blocks"][method] for r in rows])
    per = 48 if rows[0]["task"] in ("lost", "noisy", "develop") else 192
    sizes = np.array([[min(per, r["windows"] - per * i) for i in range(errors.shape[1])] for r in rows])
    n, rng = errors.shape[1], np.random.default_rng(0)
    first = rng.integers(n, size=(count, -(-n // 2)))
    pick = ((first[..., None] + np.arange(2)) % n).reshape(count, -1)[:, :n]
    return np.stack([(errors[:, p].sum(1) / sizes[:, p].sum(1)).mean() for p in pick])


def name(r):
    return f"develop {r['case']}" if r["task"] == "develop" else r["task"]


def table(rows):
    mine, out = draws(rows, BASE), {}
    seeds = sorted({r["seed"] for r in rows})
    per_seed = lambda m: np.array([np.mean([r["mse"][m] for r in rows if r["seed"] == s]) for s in seeds])
    for m in rows[0]["mse"]:
        e = per_seed(m)
        out[m] = {"error": float(e.mean()), "seed_sd": float(e.std(ddof=1)) if len(e) > 1 else 0.0,
                  "v6_cut": float(100 * (1 - per_seed(BASE).mean() / e.mean())),
                  "interval": np.percentile(100 * (1 - mine / draws(rows, m)), [2.5, 97.5]).tolist()}
    return out


def main():
    groups = collections.defaultdict(list)
    for path in sorted(glob.glob(sys.argv[1])):
        for r in json.load(open(path)):
            s = r["shift"]
            own = r["task"] in ("lost", "noisy", "develop")
            groups[name(r), r["period"], s if s in ("normal", "several") or not own else "broken shortcut" if s in BREAKS else "sensor fault"].append(r)
            if own and s not in ("normal", "several"):
                groups[name(r), r["period"], "- " + s].append(r)
    result = {" | ".join(k): table(v) for k, v in groups.items()}
    faults = {k.split(" | ")[2]: v for k, v in result.items() if k.startswith("sensorfault") and "normal" not in k}
    if faults:
        clean = result["sensorfault | test | normal"]
        result["sensorfault summary"] = {}
        for m in clean:
            worst = max(faults, key=lambda f: faults[f][m]["error"])
            result["sensorfault summary"][m] = {
                "clean": clean[m]["error"], "worst": faults[worst][m]["error"], "worst_fault": worst,
                "worst_ratio": faults[worst][m]["error"] / clean[m]["error"], "mean_fault": float(np.mean([v[m]["error"] for v in faults.values()]))}
    for k, v in result.items():
        if " | - " in k:
            continue
        print("\n" + k)
        for m, r in v.items():
            if "worst" in r:
                print(f"  {m:38s} clean {r['clean']:.3f}  mean fault {r['mean_fault']:.3f}  worst {r['worst']:.3f} x{r['worst_ratio']:.2f} {r['worst_fault']}")
            else:
                print(f"  {m:38s} {r['error']:.3f} sd {r['seed_sd']:.3f}   version 6 cuts {r['v6_cut']:7.1f}% [{r['interval'][0]:.0f}, {r['interval'][1]:.0f}]")
    if len(sys.argv) > 2:
        json.dump(result, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
