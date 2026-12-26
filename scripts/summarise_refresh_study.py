"""Tables for docs/REFRESH_STUDY_RESULT.md from runs/refresh/*.json."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.repair_v3.task import SENSOR_FAULTS, SHORTCUT_BREAKS

AGES = np.array([7, 10, 14, 21, 30, 45, 60, 75, 90])
REFRESH = (7, 14, 21, 30, 45, 60, 83)                     # days between refreshes
GROUPS = {"normal": ("normal",), "broken link": SHORTCUT_BREAKS, "sensor fault": SENSOR_FAULTS}


def over_interval(curve, days):
    """Average of a [..., age] curve while the week ages from 7 to 7 + days, straight lines between ages."""
    at = np.linspace(7, 7 + days, 201)
    values = np.apply_along_axis(lambda c: np.interp(at, AGES, c), -1, curve)
    return np.trapezoid(values, at, axis=-1) / days if hasattr(np, "trapezoid") else np.trapz(values, at, axis=-1) / days


def longest(ratios, limit):
    best = None
    for days, r in zip(REFRESH, ratios):
        if r > limit:
            break
        best = days
    return best


def main():
    rows = [r for f in sorted(Path("runs/refresh").glob("*.json")) for r in json.loads(f.read_text())]
    draws, out = np.random.default_rng(0), {}
    for case in ("lost", "noisy"):
        for period in ("test", "later"):
            for group, shifts in GROUPS.items():
                pick = [r for r in rows if (r["case"], r["period"]) == (case, period) and r["shift"] in shifts]
                windows, key = pick[0]["windows"], f"{case} | {period} | {group}"
                count = np.minimum(96, windows - 96 * np.arange(len(pick[0]["blocks"]["version 5"])))
                out[key] = entry = {"windows": windows, "runs": len({r["seed"] for r in pick}), "age": {}, "refresh": {}}
                chosen = draws.integers(0, len(count), (2000, len(count)))
                curves = {}
                for m in pick[0]["blocks"]:
                    total = np.array([np.mean([r["blocks"][m] for r in pick if r["age"] == a], 0) for a in AGES])      # [age, block]
                    curves[m] = total.sum(1) / count.sum(), (total[:, chosen].sum(2) / count[chosen].sum(1)).T          # [age], [draw, age]
                    entry["age"][m] = [round(v, 4) for v in curves[m][0]]
                    entry["refresh"][m] = [round(float(over_interval(curves[m][0], d)), 4) for d in REFRESH]
                own, drawn = curves["version 5"]
                ratio = [over_interval(own, d) / over_interval(own, 7) for d in REFRESH]
                spread = [np.percentile(over_interval(drawn, d) / over_interval(drawn, 7), (2.5, 97.5)) for d in REFRESH]
                entry["against 7 days"] = [[round(float(r), 2), *(round(float(q), 2) for q in s)] for r, s in zip(ratio, spread)]
                entry["longest"] = {str(limit): longest(ratio, limit) for limit in (1.25, 1.5, 2.0)}
                entry["cut in %"] = {m: [[round(100 * (1 - float(over_interval(own, d) / over_interval(curves[m][0], d)))),
                                          *(round(float(q)) for q in np.percentile(100 * (1 - over_interval(drawn, d) / over_interval(curves[m][1], d)), (2.5, 97.5)))]
                                         for d in REFRESH] for m in curves if m != "version 5"}
                print(f"\n{key}  ({entry['runs']} runs)\n  age          ", *AGES)
                for m, v in entry["age"].items():
                    print(f"  {m:13}", *(f"{x:.3f}" for x in v))
                print("  refresh every", *REFRESH, "\n  version 5    ", *(f"{x:.3f}" for x in entry["refresh"]["version 5"]))
                print("  ratio        ", *entry["against 7 days"], "\n  longest      ", entry["longest"])
                for m, v in entry["cut in %"].items():
                    print(f"  cut v {m:13}", *v)
    Path("docs/results/refresh_study_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
