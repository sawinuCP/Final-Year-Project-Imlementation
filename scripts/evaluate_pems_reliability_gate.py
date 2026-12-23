"""One fixed risk gate trained on early validation; held-out fault audit later.

See docs/PEMS_BAY_RELIABILITY_GATE_PROTOCOL.md. No test observations are
scored, and the two saved forecasters are never retrained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

try:
    from audit_pems_bay_multifault import CASES, apply_case
    from replay_pems_stuck_variance_gate import load_model, target_history_variance
    from run_pems_bay_routes import load_fixed_task, predict
    from screen_metr_la_faults import detector_score, features_by_route
    from screen_metr_la_feasibility import ALPHA, HORIZON, LOOKBACK, score
except ModuleNotFoundError:
    from scripts.audit_pems_bay_multifault import CASES, apply_case
    from scripts.replay_pems_stuck_variance_gate import load_model, target_history_variance
    from scripts.run_pems_bay_routes import load_fixed_task, predict
    from scripts.screen_metr_la_faults import detector_score, features_by_route
    from scripts.screen_metr_la_feasibility import ALPHA, HORIZON, LOOKBACK, score


FIT_CASES = ("normal", "offset_05", "noise_05", "outage_full")
HELD_OUT = ("ramp_05", "spike_3", "lag_2", "partial_stuck_6")
GAP = LOOKBACK + HORIZON


def risk_features(x: np.ndarray, full: np.ndarray, neighbor: np.ndarray,
                  history_detector: Ridge, channels: int) -> np.ndarray:
    """All features are available from observed history and saved forecasts."""
    view = x.reshape(-1, LOOKBACK, channels)
    target = view[:, :, 0]
    others = view[:, :, 1:]
    _, other_flat = features_by_route(x, channels)
    expected = history_detector.predict(other_flat)
    residual = target - expected
    delta = np.diff(target, axis=1)
    forecast_delta = full - neighbor
    return np.column_stack((
        np.std(target, axis=1),
        np.mean(np.abs(delta), axis=1),
        target[:, -1] - target[:, 0],
        np.mean(np.abs(residual), axis=1),
        np.max(np.abs(residual), axis=1),
        np.mean(np.std(others, axis=1), axis=1),
        np.mean(np.abs(forecast_delta), axis=1),
        np.mean(forecast_delta, axis=1),
    )).astype(np.float32)


def per_window_mse(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.mean((pred - y) ** 2, axis=1)


def aggregate_cases(rows: dict, cases: tuple[str, ...], route: str) -> dict:
    mses = [rows[case][route]["standardized_mse"] for case in cases]
    maes = [rows[case][route]["speed_mae"] for case in cases]
    return {"mean_mse": float(np.mean(mses)), "worst_mse": float(np.max(mses)),
            "mean_speed_mae": float(np.mean(maes))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/PEMS-BAY.csv"))
    parser.add_argument("--feasibility", type=Path, default=Path("runs/pems_bay_feasibility.json"))
    parser.add_argument("--fault-screen", type=Path, default=Path("runs/pems_bay_fault_screen.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/pems_bay_reliability_gate.json"))
    args = parser.parse_args()
    groups, target_std, selected, feasible, _ = load_fixed_task(
        args.csv, args.feasibility, args.fault_screen)
    channels = 1 + len(selected["neighbors"])
    train_x, _ = groups["train"]
    early_x, early_y = groups["early"]
    later_x, later_y = groups["later"]
    midpoint = len(early_x) // 2
    fit_x, fit_y = early_x[:midpoint], early_y[:midpoint]
    cal_x = early_x[midpoint + GAP:]
    if not len(cal_x):
        raise ValueError("No separated early-validation calibration windows")
    _, train_other = features_by_route(train_x, channels)
    target_train = train_x.reshape(-1, LOOKBACK, channels)[:, :, 0]
    history_detector = Ridge(alpha=ALPHA).fit(train_other, target_train)
    variance_threshold = float(np.quantile(target_history_variance(early_x, channels), 0.01))
    disagreement_threshold = float(np.quantile(detector_score(history_detector, early_x, channels), 0.99))
    device = torch.device("cpu")
    output = {
        "dataset": "PEMS-BAY", "target": selected["target"],
        "source_csv_sha256": feasible["csv_sha256"],
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "fit_cases": FIT_CASES, "held_out_cases": HELD_OUT,
        "all_cases": CASES, "early_gate_fit_windows": len(fit_x),
        "early_normal_calibration_windows": len(cal_x),
        "later_windows": len(later_x),
        "threshold_policy": "max(0, 95th percentile of risk on separated early-normal calibration)",
        "seeds": {},
        "note": "Limited supervised forecast-risk gate; future targets train it on early validation but never enter inference features. Later validation is development evidence; test sealed. No causal or weight-repair claim.",
    }
    with zipfile.ZipFile(args.archive) as archive:
        if archive.testzip() is not None:
            raise ValueError("Damaged results ZIP")
        prefix = "runs/pems_bay_study/"
        manifest = json.loads(archive.read(prefix + "manifest.json"))
        bundled_screen = json.loads(archive.read(prefix + "feasibility.json"))
        if (manifest.get("quick_smoke_only") or manifest.get("test_period_scored")
                or manifest.get("screen_target") != selected["target"]
                or bundled_screen.get("csv_sha256") != feasible["csv_sha256"]):
            raise ValueError("Archive does not match the fixed full PEMS-BAY study")
        output["source_git_commit"] = manifest["git_commit"]
        for seed in manifest["seeds"]:
            full_model = load_model(archive, seed, "raw_full", channels)
            other_model = load_model(archive, seed, "neighbor_only", channels)
            dropout_model = load_model(archive, seed, "raw_target_dropout", channels)
            fit_neighbor = predict(other_model, fit_x, "neighbor_only", channels, device, 128)
            features, labels = [], []
            for case in FIT_CASES:
                view = apply_case(fit_x, case, channels)
                full = predict(full_model, view, "raw_full", channels, device, 128)
                features.append(risk_features(view, full, fit_neighbor, history_detector, channels))
                labels.append(np.clip(per_window_mse(fit_y, full) -
                                      per_window_mse(fit_y, fit_neighbor), -1.0, 1.0))
            gate = HistGradientBoostingRegressor(
                max_iter=100, learning_rate=0.05, max_leaf_nodes=15,
                l2_regularization=1.0, random_state=seed)
            gate.fit(np.concatenate(features), np.concatenate(labels))
            cal_full = predict(full_model, cal_x, "raw_full", channels, device, 128)
            cal_neighbor = predict(other_model, cal_x, "neighbor_only", channels, device, 128)
            cal_risk = gate.predict(risk_features(
                cal_x, cal_full, cal_neighbor, history_detector, channels))
            threshold = max(0.0, float(np.quantile(cal_risk, 0.95)))
            later_neighbor = predict(other_model, later_x, "neighbor_only", channels, device, 128)
            rows = {}
            for case in CASES:
                view = apply_case(later_x, case, channels)
                full = predict(full_model, view, "raw_full", channels, device, 128)
                dropout = predict(dropout_model, view, "raw_target_dropout", channels, device, 128)
                risk = gate.predict(risk_features(view, full, later_neighbor,
                                                  history_detector, channels))
                flags = {
                    "risk": risk > threshold,
                    "variance": target_history_variance(view, channels) < variance_threshold,
                    "disagreement": detector_score(history_detector, view, channels) > disagreement_threshold,
                }
                row = {"raw_full": score(later_y, full, target_std),
                       "raw_target_dropout": score(later_y, dropout, target_std),
                       "neighbor_only": score(later_y, later_neighbor, target_std)}
                for name, flagged in flags.items():
                    row[name + "_gate"] = score(
                        later_y, np.where(flagged[:, None], later_neighbor, full), target_std)
                    row[name + "_flag_rate"] = float(flagged.mean())
                rows[case] = row
            routes = ("raw_full", "raw_target_dropout", "neighbor_only",
                      "risk_gate", "variance_gate", "disagreement_gate")
            held_out = {route: aggregate_cases(rows, HELD_OUT, route) for route in routes}
            full_clean = rows["normal"]["raw_full"]["standardized_mse"]
            best_simple = min(held_out["raw_target_dropout"]["mean_mse"],
                              held_out["neighbor_only"]["mean_mse"])
            passes = {
                "clean": rows["normal"]["risk_gate"]["standardized_mse"] <= 1.10 * full_clean,
                "held_out_mean": held_out["risk_gate"]["mean_mse"] <= 0.95 * best_simple,
                "held_out_worst": held_out["risk_gate"]["worst_mse"] <=
                                  1.10 * held_out["neighbor_only"]["worst_mse"],
            }
            output["seeds"][str(seed)] = {
                "risk_threshold": threshold,
                "calibration_normal_flag_rate": float(np.mean(cal_risk > threshold)),
                "cases": rows, "held_out_aggregate": held_out,
                "development_screens": passes,
                "all_screens_pass": all(passes.values()),
            }
            print(f"Seed {seed}: clean risk/full MSE "
                  f"{rows['normal']['risk_gate']['standardized_mse']:.4f}/{full_clean:.4f}; "
                  f"held-out risk/dropout/neighbor mean "
                  f"{held_out['risk_gate']['mean_mse']:.4f}/"
                  f"{held_out['raw_target_dropout']['mean_mse']:.4f}/"
                  f"{held_out['neighbor_only']['mean_mse']:.4f}; screens={passes}", flush=True)
    output["both_seeds_pass"] = all(row["all_screens_pass"] for row in output["seeds"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Both seeds pass: {output['both_seeds_pass']}. Wrote {args.output}")


if __name__ == "__main__":
    main()
