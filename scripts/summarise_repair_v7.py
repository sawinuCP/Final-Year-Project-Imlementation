"""Tables for docs/REPAIR_V7_RESULT.md.

Usage: python scripts/summarise_repair_v7.py "runs/v7_final/*.json" [output.json]
Errors are averaged over seeds and the three ages of the trusted week. Intervals resample 384-hour stretches of
time for our own task and 16-day stretches for the others (two stored blocks in both cases).
"""

from __future__ import annotations

import collections
import glob
import json
import sys

import numpy as np

BASE = "version 7"
BREAKS = ("sign_flip", "inversion", "lagged_inversion", "proxy_lost")


def draws(rows, method, count=2000):
    errors = np.array([r["blocks"][method] for r in rows])
    per = 48 if rows[0]["task"] in ("lost", "noisy", "unseen") else 192
    sizes = np.array([[min(per, r["windows"] - per * i) for i in range(errors.shape[1])] for r in rows])
    n, rng = errors.shape[1], np.random.default_rng(0)
    first = rng.integers(n, size=(count, -(-n // 2)))
    pick = ((first[..., None] + np.arange(2)) % n).reshape(count, -1)[:, :n]
    return np.stack([(errors[:, p].sum(1) / sizes[:, p].sum(1)).mean() for p in pick])


def name(r):
    return f"unseen {r['station']} {r['case']}" if r["task"] == "unseen" else r["task"]


def table(rows):
    mine, out = draws(rows, BASE), {}
    seeds = sorted({r["seed"] for r in rows})
    per_seed = lambda m: np.array([np.mean([r["mse"][m] for r in rows if r["seed"] == s]) for s in seeds])
    for m in rows[0]["mse"]:
        e = per_seed(m)
        out[m] = {"error": float(e.mean()), "seed_sd": float(e.std(ddof=1)) if len(e) > 1 else 0.0,
                  "v7_cut": float(100 * (1 - per_seed(BASE).mean() / e.mean())),
                  "interval": np.percentile(100 * (1 - mine / draws(rows, m)), [2.5, 97.5]).tolist()}
    return out


def overall(groups, cells, rival):
    """Geometric mean, over sets and kinds of data, of version 7's error divided by the rival's. Below 1 is better."""
    point = lambda rows, m: np.mean([r["mse"][m] for r in rows])
    ratio = np.exp(np.mean([np.log(point(groups[c], BASE) / point(groups[c], rival)) for c in cells]))
    many = np.exp(np.mean([np.log(draws(groups[c], BASE) / draws(groups[c], rival)) for c in cells], 0))
    return {"ratio": float(ratio), "interval": np.percentile(many, [2.5, 97.5]).tolist(),
            "worst": float(max(point(groups[c], BASE) / point(groups[c], rival) for c in cells))}


def main():
    groups = collections.defaultdict(list)
    for path in sorted(glob.glob(sys.argv[1])):
        for r in json.load(open(path)):
            s = r["shift"]
            own = r["task"] in ("lost", "noisy", "unseen")
            groups[name(r), r["period"], s if s == "normal" or not own else "broken shortcut" if s in BREAKS else "sensor fault"].append(r)
            if own and s != "normal":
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
        if " | - " in k or k == "overall":
            continue
        print("\n" + k)
        for m, r in v.items():
            if "worst" in r:
                print(f"  {m:38s} clean {r['clean']:.3f}  mean fault {r['mean_fault']:.3f}  worst {r['worst']:.3f} x{r['worst_ratio']:.2f} {r['worst_fault']}")
            else:
                print(f"  {m:38s} {r['error']:.3f} sd {r['seed_sd']:.3f}   version 7 cuts {r['v7_cut']:7.1f}% [{r['interval'][0]:.0f}, {r['interval'][1]:.0f}]")
    result["overall"] = {}
    for part, keep in (("ETTh1", ("lost", "noisy")), ("unseen", ("unseen",))):
        cells = [k for k in groups if k[0].split()[0] in keep and not k[2].startswith("- ")]
        if cells:
            result["overall"][part] = {m: overall(groups, cells, m) for m in groups[cells[0]][0]["mse"] if m != BASE}
            print(f"\noverall, {part}: error of version 7 divided by the rival's, over {len(cells)} sets")
            for m, r in result["overall"][part].items():
                print(f"  {m:38s} {r['ratio']:.3f} [{r['interval'][0]:.3f}, {r['interval'][1]:.3f}]  worst set {r['worst']:.2f}")
    if len(sys.argv) > 2:
        json.dump(result, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
