"""Apply the pass rules of docs/REPAIR_V5_PROTOCOL.md to saved runs.

Usage: python scripts/summarise_repair_v5.py "runs/v5_final/*.json" [output.json]
Errors are averaged over seeds, the three ages and the shifts of a group. Intervals resample
384-hour stretches of time, keeping all methods, ages, shifts and seeds together.
"""

from __future__ import annotations

import collections
import glob
import json
import sys

import numpy as np

BREAKS = ("sign_flip", "inversion", "lagged_inversion", "proxy_lost")
DRAWS, STRETCH = 2000, 2                                  # stored blocks of 192 hours per stretch


def group(shift):
    return "normal" if shift == "normal" else "break" if shift in BREAKS else "fault"


def read(pattern):
    """{(station, case): {group: [rows]}}"""
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in sorted(glob.glob(pattern)):
        for row in json.load(open(path))["rows"]:
            out[row["station"] + " " + row["period"], row["case"]][group(row["shift"])].append(row)
    return out


def average(rows, method, only=None):
    return float(np.mean([r["mse"][method] for r in rows if only is None or r["seed"] == only]))


def draws(rows, method, rng_seed=0):
    """Resampled average errors; the same seed gives the same stretches for every method."""
    errors = np.array([r["blocks"][method] for r in rows])
    counts = np.array([r["counts"] for r in rows])
    n, rng = errors.shape[1], np.random.default_rng(rng_seed)
    first = rng.integers(n, size=(DRAWS, -(-n // STRETCH)))
    pick = ((first[..., None] + np.arange(STRETCH)) % n).reshape(DRAWS, -1)[:, :n]
    return np.stack([(errors[:, p].sum(1) / counts[:, p].sum(1)).mean() for p in pick])


def compare(rows, other):
    """How much lower v5's error is than the other method's, in percent."""
    cut = lambda a, b: 100 * (1 - a / b)
    seeds = sorted({r["seed"] for r in rows})
    result = {"v5": average(rows, "v5"), other: average(rows, other)}
    result["cut"] = cut(result["v5"], result[other])
    result["seeds_better"] = sum(average(rows, "v5", s) < average(rows, other, s) for s in seeds)
    if "blocks" in rows[0]:
        result["interval"] = np.percentile(cut(draws(rows, "v5"), draws(rows, other)), [2.5, 97.5]).tolist()
    return result


def rules(groups, case):
    better = lambda c, least=0: c["cut"] >= least and c.get("interval", [1])[0] > 0
    checks = {
        "1 breaks: beats no repair": (compare(groups["break"], "no_repair"), lambda c: better(c, 20 if case == "lost" else 5)),
        "2 breaks: beats old reading": (compare(groups["break"], "old_reading"), better),
        "3 breaks: beats fault training": (compare(groups["break"], "fault_training"), better),
        "4 breaks: beats plain averaging": (compare(groups["break"], "average_all"), better),
        "5 normal: at most 2% worse than no repair": (compare(groups["normal"], "no_repair"), lambda c: c["cut"] >= -2),
        "6 faults: not worse than no repair": (compare(groups["fault"], "no_repair"), lambda c: c["cut"] >= 0),
    }
    return {name: {"passed": bool(test(c)), **c} for name, (c, test) in checks.items()}


def main():
    result = {}
    for (place, case), groups in sorted(read(sys.argv[1]).items()):
        methods = list(groups["normal"][0]["mse"])
        entry = result[f"{place} {case}"] = {
            "seeds": len({r["seed"] for r in groups["normal"]}),
            "rules": rules(groups, case),
            "error": {g: {m: average(rows, m) for m in methods} for g, rows in groups.items()},
            "by_age": {g: {a: {m: average([r for r in rows if r["age"] == a], m) for m in methods}
                           for a in sorted({r["age"] for r in rows})} for g, rows in groups.items()},
            "warned": {g: float(np.mean([r["warned"] for r in rows])) for g, rows in groups.items()},
            "right": {g: float(np.mean([r["right"] for r in rows])) for g, rows in groups.items()}}
        print(f"\n{place} {case} ({entry['seeds']} seeds): {sum(r['passed'] for r in entry['rules'].values())} of 6")
        for name, r in entry["rules"].items():
            lo_hi = "[{:.0f}, {:.0f}]".format(*r["interval"]) if "interval" in r else ""
            print(f"  {'pass' if r['passed'] else 'FAIL'}  {name:44s} {r['cut']:6.1f}% {lo_hi:12s} seeds {r['seeds_better']}")
    if len(sys.argv) > 2:
        json.dump(result, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
