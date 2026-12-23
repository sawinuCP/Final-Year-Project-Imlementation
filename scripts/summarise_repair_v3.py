"""Apply the frozen pass rules in docs/REPAIR_V3_PROTOCOL.md to the saved runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

BREAKS = ("shortcut:sign_flip", "shortcut:inversion", "shortcut:lagged_inversion", "shortcut:proxy_lost")
BLOCK = 96      # scored windows are two hours apart, so one block covers 192 hours


def interval(top, bottom, rng, draws=2000):
    """95% interval for 100*(1 - mean(top)/mean(bottom)), resampling time blocks. Inputs: [windows]."""
    blocks = np.array_split(np.arange(len(top)), max(1, len(top) // BLOCK))
    t, b = (np.array([v[i].sum() for i in blocks]) for v in (top, bottom))
    pick = rng.integers(0, len(blocks), (draws, len(blocks)))
    return np.percentile(100 * (1 - t[pick].sum(1) / b[pick].sum(1)), [2.5, 97.5]).round(1).tolist()


def summarise(paths):
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    errors = [torch.load(p.with_suffix(".windows.pt")) for p in paths]
    rng = np.random.default_rng(0)

    def curve(cases, route):
        return np.mean([[e[c][route].float().numpy() for c in cases] for e in errors], axis=(0, 1))

    def reduction(route, reference, cases):
        a, b = curve(cases, route), curve(cases, reference)
        per_seed = [100 * (1 - sum(float(e[c][route].float().mean()) for c in cases)
                           / sum(float(e[c][reference].float().mean()) for c in cases)) for e in errors]
        half = len(a) // 2
        return {"percent": round(100 * (1 - a.mean() / b.mean()), 1), "ci95": interval(a, b, rng),
                "per_seed": np.round(per_seed, 1).tolist(),
                "first_half": round(100 * (1 - a[:half].mean() / b[:half].mean()), 1),
                "second_half": round(100 * (1 - a[half:].mean() / b[half:].mean()), 1)}

    def average(fn):
        return round(float(np.mean([fn(r) for r in runs])), 4)

    names, routes = list(runs[0]["cases"]), list(runs[0]["cases"]["normal"]["mse"])
    out = {"seeds": [r["seed"] for r in runs], "split": runs[0]["split"], "ot_bias": runs[0]["ot_bias"],
           "scored_windows": runs[0]["scored_windows"],
           "ot_mse": {r: {c: average(lambda j: j["cases"][c]["mse"][r]["ot"]) for c in names} for r in routes},
           "all_sensor_mse": {r: {c: average(lambda j: j["cases"][c]["mse"][r]["all"]) for c in names} for r in routes},
           "ot_correlation": {r: {c: average(lambda j: j["cases"][c]["mse"][r]["ot_correlation"]) for c in names} for r in routes},
           "alarm_rate": {c: average(lambda j: j["cases"][c]["alarm_rate"]) for c in names},
           "right_sensor_rate": {c: average(lambda j: j["cases"][c]["right_sensor_rate"]) for c in names if c != "normal"},
           "coverage90_before": {c: average(lambda j: j["cases"][c]["uncertainty_before"]["coverage"]["0.9"]) for c in names},
           "coverage90_after": {c: average(lambda j: j["cases"][c]["uncertainty_after"]["coverage"]["0.9"]) for c in names},
           "crps_before": {c: average(lambda j: j["cases"][c]["uncertainty_before"]["crps"]) for c in names},
           "crps_after": {c: average(lambda j: j["cases"][c]["uncertainty_after"]["crps"]) for c in names},
           "ece_before": {c: average(lambda j: j["cases"][c]["uncertainty_before"]["ece"]) for c in names},
           "ece_after": {c: average(lambda j: j["cases"][c]["uncertainty_after"]["ece"]) for c in names},
           "latency_ms": {k: average(lambda j: j["latency_cpu_batch1"][k]["median_ms"]) for k in runs[0]["latency_cpu_batch1"]}}
    faults = [c for c in names if c.startswith("fault:")]
    out["reduction"] = {"repair_vs_none_on_shortcut_breaks": reduction("self_repair", "no_repair", BREAKS),
                        "repair_vs_fault_training_on_shortcut_breaks": reduction("self_repair", "fault_augmentation", BREAKS),
                        "repair_vs_none_on_sensor_faults": reduction("self_repair", "no_repair", faults),
                        "repair_vs_fault_training_on_sensor_faults": reduction("self_repair", "fault_augmentation", faults),
                        "repair_vs_none_on_normal": reduction("self_repair", "no_repair", ["normal"])}
    main = out["reduction"]["repair_vs_none_on_shortcut_breaks"]
    other = out["reduction"]["repair_vs_fault_training_on_shortcut_breaks"]
    mean = lambda table: float(np.mean([table[c] for c in BREAKS]))
    extra = out["latency_ms"]["full_repair"] - out["latency_ms"]["forecast"]
    out["rules"] = {
        "1_error_cut_25_percent": main["percent"] >= 25 and main["ci95"][0] > 0,
        "2_holds_in_both_halves": min(main["first_half"], main["second_half"]) > 0,
        "3_detects_80_percent": mean(out["alarm_rate"]) >= 0.8 and out["alarm_rate"]["normal"] <= 0.10,
        "4_normal_cost_within_5_percent": out["reduction"]["repair_vs_none_on_normal"]["percent"] >= -5,
        "5_better_uncertainty": mean(out["crps_after"]) < mean(out["crps_before"]) and mean(out["ece_after"]) < mean(out["ece_before"]),
        "6_added_latency_under_2ms": extra < 2,
        "7_beats_training_on_faults": other["percent"] > 0 and other["ci95"][0] > 0}
    out["mean_detection_on_shortcut_breaks"] = round(mean(out["alarm_rate"]), 3)
    out["added_latency_ms"] = round(extra, 2)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarise(args.runs)
    args.output.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("rules", "reduction", "alarm_rate", "latency_ms")}, indent=1, default=float))
