"""CPU replay of a fixed target-sensor fault suite on saved PEMS-BAY models.

The fault suite is documented in docs/PEMS_BAY_MULTIFAULT_AUDIT_PROTOCOL.md.
Only train and validation windows are used; the test period remains sealed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

try:
    from replay_pems_stuck_variance_gate import load_model, target_history_variance
    from run_pems_bay_routes import load_fixed_task, predict
    from screen_metr_la_faults import detector_score, features_by_route
    from screen_metr_la_feasibility import ALPHA, LOOKBACK, score
except ModuleNotFoundError:
    from scripts.replay_pems_stuck_variance_gate import load_model, target_history_variance
    from scripts.run_pems_bay_routes import load_fixed_task, predict
    from scripts.screen_metr_la_faults import detector_score, features_by_route
    from scripts.screen_metr_la_feasibility import ALPHA, LOOKBACK, score


CASES = ("normal", "offset_05", "ramp_05", "noise_05", "spike_3",
         "lag_2", "partial_stuck_6", "outage_full", "stuck_full")
CASE_SEEDS = {"noise_05": 202601, "spike_3": 202602}


def apply_case(features: np.ndarray, case: str, channels: int) -> np.ndarray:
    """Corrupt only observed target history; never reads labels or neighbors."""
    if case not in CASES:
        raise ValueError(f"Unknown case: {case}")
    view = features.copy().reshape(-1, LOOKBACK, channels)
    target = view[:, :, 0].copy()
    if case == "offset_05":
        view[:, :, 0] = target + 0.5
    elif case == "ramp_05":
        view[:, :, 0] = target + np.linspace(0.0, 0.5, LOOKBACK, dtype=np.float32)
    elif case == "noise_05":
        rng = np.random.default_rng(CASE_SEEDS[case])
        view[:, :, 0] = target + rng.normal(0.0, 0.5, target.shape)
    elif case == "spike_3":
        rng = np.random.default_rng(CASE_SEEDS[case])
        steps = rng.integers(0, LOOKBACK, len(view))
        view[np.arange(len(view)), steps, 0] += 3.0
    elif case == "lag_2":
        view[:, 2:, 0] = target[:, :-2]
        view[:, :2, 0] = target[:, :1]
    elif case == "partial_stuck_6":
        view[:, 6:, 0] = target[:, 5:6]
    elif case == "outage_full":
        view[:, :, 0] = 0.0
    elif case == "stuck_full":
        view[:, :, 0] = target[:, :1]
    return view.reshape(features.shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/PEMS-BAY.csv"))
    parser.add_argument("--feasibility", type=Path, default=Path("runs/pems_bay_feasibility.json"))
    parser.add_argument("--fault-screen", type=Path, default=Path("runs/pems_bay_fault_screen.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/pems_bay_multifault_audit.json"))
    args = parser.parse_args()
    groups, target_std, selected, feasible, _ = load_fixed_task(
        args.csv, args.feasibility, args.fault_screen)
    channels = 1 + len(selected["neighbors"])
    train_x, _ = groups["train"]
    early_x, _ = groups["early"]
    later_x, later_y = groups["later"]
    variance_threshold = float(np.quantile(target_history_variance(early_x, channels), 0.01))
    _, train_other = features_by_route(train_x, channels)
    target_train = train_x.reshape(-1, LOOKBACK, channels)[:, :, 0]
    detector = Ridge(alpha=ALPHA).fit(train_other, target_train)
    disagreement_threshold = float(np.quantile(detector_score(detector, early_x, channels), 0.99))
    views = {case: apply_case(later_x, case, channels) for case in CASES}
    flags = {case: {
        "variance": target_history_variance(view, channels) < variance_threshold,
        "disagreement": detector_score(detector, view, channels) > disagreement_threshold,
    } for case, view in views.items()}
    output = {
        "dataset": "PEMS-BAY", "target": selected["target"], "cases": CASES,
        "source_csv_sha256": feasible["csv_sha256"],
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "random_case_seeds": CASE_SEEDS,
        "variance_threshold": variance_threshold,
        "disagreement_threshold": disagreement_threshold,
        "windows": len(later_x), "seeds": {},
        "note": "Saved-checkpoint, target-input-only validation stress audit. Cases and controls fixed in docs/PEMS_BAY_MULTIFAULT_AUDIT_PROTOCOL.md; test sealed. Development evidence, not independent confirmation.",
    }
    with zipfile.ZipFile(args.archive) as archive:
        if archive.testzip() is not None:
            raise ValueError("Damaged results archive")
        prefix = "runs/pems_bay_study/"
        manifest = json.loads(archive.read(prefix + "manifest.json"))
        bundled_screen = json.loads(archive.read(prefix + "feasibility.json"))
        if (manifest.get("quick_smoke_only") or manifest.get("test_period_scored")
                or manifest.get("screen_target") != selected["target"]
                or bundled_screen.get("csv_sha256") != feasible["csv_sha256"]):
            raise ValueError("Archive does not match the fixed full PEMS-BAY study")
        output["source_git_commit"] = manifest["git_commit"]
        for seed in manifest["seeds"]:
            models = {route: load_model(archive, seed, route, channels)
                      for route in ("raw_full", "raw_target_dropout", "neighbor_only")}
            neighbor = predict(models["neighbor_only"], later_x, "neighbor_only",
                               channels, torch.device("cpu"), 128)
            case_rows = {}
            for case, view in views.items():
                full = predict(models["raw_full"], view, "raw_full", channels,
                               torch.device("cpu"), 128)
                dropout = predict(models["raw_target_dropout"], view, "raw_target_dropout",
                                  channels, torch.device("cpu"), 128)
                row = {"raw_full": score(later_y, full, target_std),
                       "raw_target_dropout": score(later_y, dropout, target_std),
                       "neighbor_only": score(later_y, neighbor, target_std)}
                for detector_name, case_flags in flags[case].items():
                    row[f"{detector_name}_gate"] = score(
                        later_y, np.where(case_flags[:, None], neighbor, full), target_std)
                    row[f"{detector_name}_flag_rate"] = float(case_flags.mean())
                case_rows[case] = row
            clean_mse = case_rows["normal"]["raw_full"]["standardized_mse"]
            for case in CASES[1:]:
                case_rows[case]["full_to_clean_ratio"] = (
                    case_rows[case]["raw_full"]["standardized_mse"] / clean_mse)
            aggregate = {route: {
                "mean_fault_mse": float(np.mean([case_rows[case][route]["standardized_mse"]
                                                  for case in CASES[1:]])),
                "worst_fault_mse": float(max(case_rows[case][route]["standardized_mse"]
                                             for case in CASES[1:])),
            } for route in ("raw_full", "raw_target_dropout", "neighbor_only",
                            "variance_gate", "disagreement_gate")}
            output["seeds"][str(seed)] = {"cases": case_rows, "aggregate": aggregate}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    for seed, results in output["seeds"].items():
        print(f"Seed {seed}: clean full MSE {results['cases']['normal']['raw_full']['standardized_mse']:.4f}")
        for case in CASES[1:]:
            row = results["cases"][case]
            print(f"  {case}: full {row['raw_full']['standardized_mse']:.4f}, "
                  f"dropout {row['raw_target_dropout']['standardized_mse']:.4f}, "
                  f"neighbor {row['neighbor_only']['standardized_mse']:.4f}, "
                  f"variance gate {row['variance_gate']['standardized_mse']:.4f}, "
                  f"disagreement gate {row['disagreement_gate']['standardized_mse']:.4f}")
        print("  aggregate", json.dumps(results["aggregate"]))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
