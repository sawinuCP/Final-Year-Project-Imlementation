"""One-time PEMS-BAY chronological test replay under a frozen protocol.

Read docs/PEMS_BAY_FINAL_TEST_PROTOCOL.md before running. This script must be
committed before execution; no model or threshold is selected on test data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

try:
    from audit_pems_bay_multifault import CASES, apply_case
    from evaluate_pems_reliability_gate import FIT_CASES, GAP, HELD_OUT, aggregate_cases, per_window_mse, risk_features
    from replay_pems_stuck_variance_gate import load_model, target_history_variance
    from run_pems_bay_routes import load_fixed_task, predict
    from screen_metr_la_faults import detector_score, features_by_route
    from screen_metr_la_feasibility import (
        ALPHA, HORIZON, LOOKBACK, TRAIN_FRACTION, VALIDATION_FRACTION,
        causal_fill, score, sha256, windows,
    )
except ModuleNotFoundError:
    from scripts.audit_pems_bay_multifault import CASES, apply_case
    from scripts.evaluate_pems_reliability_gate import (
        FIT_CASES, GAP, HELD_OUT, aggregate_cases, per_window_mse, risk_features,
    )
    from scripts.replay_pems_stuck_variance_gate import load_model, target_history_variance
    from scripts.run_pems_bay_routes import load_fixed_task, predict
    from scripts.screen_metr_la_faults import detector_score, features_by_route
    from scripts.screen_metr_la_feasibility import (
        ALPHA, HORIZON, LOOKBACK, TRAIN_FRACTION, VALIDATION_FRACTION,
        causal_fill, score, sha256, windows,
    )


ROUTES = ("raw_full", "raw_target_dropout", "neighbor_only",
          "two_branch", "two_branch_target_dropout")
GATES = ("variance_gate", "disagreement_gate", "risk_gate")
ARCHIVE_SHA256 = "f73b23bd71a5d28838fa969dd39262647c102560565b084dfaefc71cad62e0ba"
SOURCE_COMMIT = "87b3e395a841691d903fd61bd2caecaed49e4c3f"


def check_audit(path: Path, archive_hash: str, csv_hash: str) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("archive_sha256") != archive_hash or record.get("source_csv_sha256") != csv_hash:
        raise ValueError(f"Development audit source mismatch: {path}")
    return record


def fit_saved_risk_gate(seed: int, full_model, other_model, detector,
                        early_x: np.ndarray, early_y: np.ndarray, channels: int):
    midpoint = len(early_x) // 2
    fit_x, fit_y = early_x[:midpoint], early_y[:midpoint]
    cal_x = early_x[midpoint + GAP:]
    device = torch.device("cpu")
    fit_neighbor = predict(other_model, fit_x, "neighbor_only", channels, device, 128)
    features, labels = [], []
    for case in FIT_CASES:
        view = apply_case(fit_x, case, channels)
        full = predict(full_model, view, "raw_full", channels, device, 128)
        features.append(risk_features(view, full, fit_neighbor, detector, channels))
        labels.append(np.clip(per_window_mse(fit_y, full) -
                              per_window_mse(fit_y, fit_neighbor), -1.0, 1.0))
    gate = HistGradientBoostingRegressor(
        max_iter=100, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=seed)
    gate.fit(np.concatenate(features), np.concatenate(labels))
    cal_full = predict(full_model, cal_x, "raw_full", channels, device, 128)
    cal_neighbor = predict(other_model, cal_x, "neighbor_only", channels, device, 128)
    cal_risk = gate.predict(risk_features(cal_x, cal_full, cal_neighbor, detector, channels))
    threshold = max(0.0, float(np.quantile(cal_risk, 0.95)))
    return gate, threshold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/PEMS-BAY.csv"))
    parser.add_argument("--feasibility", type=Path, default=Path("runs/pems_bay_feasibility.json"))
    parser.add_argument("--fault-screen", type=Path, default=Path("runs/pems_bay_fault_screen.json"))
    parser.add_argument("--multifault-audit", type=Path, default=Path("runs/pems_bay_multifault_audit.json"))
    parser.add_argument("--risk-audit", type=Path, default=Path("runs/pems_bay_reliability_gate.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/pems_bay_final_test.json"))
    parser.add_argument("--verify-only", action="store_true",
                        help="Verify archive and refit gates from early validation without reading or scoring test")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Final test output already exists: {args.output}. Do not rerun or overwrite it.")
    archive_hash = sha256(args.archive)
    if archive_hash != ARCHIVE_SHA256:
        raise ValueError("Saved checkpoint archive differs from frozen protocol")
    groups, target_std, selected, feasible, _ = load_fixed_task(
        args.csv, args.feasibility, args.fault_screen)
    if selected["target"] != "400069" or feasible["csv_sha256"] != sha256(args.csv):
        raise ValueError("PEMS-BAY source or target differs from frozen protocol")
    multifault_audit = check_audit(args.multifault_audit, archive_hash, feasible["csv_sha256"])
    risk_audit = check_audit(args.risk_audit, archive_hash, feasible["csv_sha256"])
    if (tuple(multifault_audit["cases"]) != CASES or
            tuple(risk_audit["fit_cases"]) != FIT_CASES or
            tuple(risk_audit["held_out_cases"]) != HELD_OUT):
        raise ValueError("Development cases differ from frozen protocol")
    channels = 1 + len(selected["neighbors"])
    train_x, _ = groups["train"]
    early_x, early_y = groups["early"]
    _, train_other = features_by_route(train_x, channels)
    target_train = train_x.reshape(-1, LOOKBACK, channels)[:, :, 0]
    history_detector = Ridge(alpha=ALPHA).fit(train_other, target_train)
    variance_threshold = float(np.quantile(target_history_variance(early_x, channels), 0.01))
    disagreement_threshold = float(np.quantile(detector_score(history_detector, early_x, channels), 0.99))
    if (not np.isclose(variance_threshold, multifault_audit["variance_threshold"], rtol=1e-6, atol=1e-9)
            or not np.isclose(disagreement_threshold, multifault_audit["disagreement_threshold"], rtol=1e-6, atol=1e-9)):
        raise ValueError("Simple gate thresholds do not reproduce development audit")
    prepared = {}
    with zipfile.ZipFile(args.archive) as archive:
        if archive.testzip() is not None:
            raise ValueError("Damaged saved checkpoint archive")
        prefix = "runs/pems_bay_study/"
        manifest = json.loads(archive.read(prefix + "manifest.json"))
        if (manifest.get("git_commit") != SOURCE_COMMIT
                or manifest.get("quick_smoke_only") or manifest.get("test_period_scored")
                or manifest.get("screen_target") != selected["target"]
                or tuple(manifest.get("seeds", ())) != (42, 43)):
            raise ValueError("Saved archive manifest differs from frozen protocol")
        for seed in (42, 43):
            models = {route: load_model(archive, seed, route, channels) for route in ROUTES}
            gate, threshold = fit_saved_risk_gate(seed, models["raw_full"],
                                                  models["neighbor_only"], history_detector,
                                                  early_x, early_y, channels)
            expected = risk_audit["seeds"][str(seed)]["risk_threshold"]
            if not np.isclose(threshold, expected, rtol=1e-6, atol=1e-9):
                raise ValueError(f"Risk threshold does not reproduce seed {seed} development audit")
            prepared[seed] = (models, gate, threshold)
    if args.verify_only:
        print("Pre-test checks passed: source, archive, cases, simple thresholds and both risk thresholds")
        return
    # All identity and threshold checks have now passed. Open the test period once.
    frame = pd.read_csv(args.csv)
    sensor_ids = [str(c) for c in frame.columns[1:]]
    raw = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    train_end = int(len(raw) * TRAIN_FRACTION)
    test_start = int(len(raw) * (TRAIN_FRACTION + VALIDATION_FRACTION))
    if train_end != feasible["train_end"] or test_start != feasible["test_starts"]:
        raise ValueError("Chronological split differs from frozen screen")
    filled, _, std = causal_fill(raw, train_end)
    target = sensor_ids.index(selected["target"])
    neighbors = [sensor_ids.index(name) for name in selected["neighbors"]]
    if not np.isclose(std[target], target_std, rtol=1e-6):
        raise ValueError("Train-only target scale changed")
    test_x, test_y = windows(filled, raw[:, target], target, neighbors, test_start, len(raw))
    possible_windows = len(raw) - test_start - HORIZON + 1
    case_views = {case: apply_case(test_x, case, channels) for case in CASES}
    output = {
        "protocol": "docs/PEMS_BAY_FINAL_TEST_PROTOCOL.md", "dataset": "PEMS-BAY",
        "target": selected["target"], "neighbors": selected["neighbors"],
        "source_csv_sha256": feasible["csv_sha256"], "archive_sha256": archive_hash,
        "source_checkpoint_commit": SOURCE_COMMIT,
        "evaluation_commit": subprocess.check_output(
            ["git", "-c", f"safe.directory={Path.cwd().resolve().as_posix()}", "rev-parse", "HEAD"],
            text=True).strip(),
        "train_end": train_end, "test_start": test_start,
        "test_possible_windows": possible_windows, "test_scored_windows": len(test_x),
        "test_excluded_unobserved_future_windows": possible_windows - len(test_x),
        "cases": CASES, "held_out_cases": HELD_OUT,
        "variance_threshold": variance_threshold,
        "disagreement_threshold": disagreement_threshold,
        "seeds": {},
        "note": "One-time fixed time-holdout replay for one early-selected target under synthetic faults. No test-based training, tuning or model selection; not causal or field-fault generalization.",
    }
    device = torch.device("cpu")
    for seed, (models, risk_gate, risk_threshold) in prepared.items():
        neighbor_pred = predict(models["neighbor_only"], test_x, "neighbor_only",
                                channels, device, 128)
        rows = {}
        for case, view in case_views.items():
            predictions = {route: predict(models[route], view, route, channels, device, 128)
                           for route in ROUTES if route != "neighbor_only"}
            predictions["neighbor_only"] = neighbor_pred
            full_pred = predictions["raw_full"]
            risk = risk_gate.predict(risk_features(
                view, full_pred, neighbor_pred, history_detector, channels))
            flags = {
                "variance_gate": target_history_variance(view, channels) < variance_threshold,
                "disagreement_gate": detector_score(history_detector, view, channels) > disagreement_threshold,
                "risk_gate": risk > risk_threshold,
            }
            row = {route: score(test_y, pred, target_std) for route, pred in predictions.items()}
            for name, flagged in flags.items():
                row[name] = score(test_y, np.where(flagged[:, None], neighbor_pred, full_pred), target_std)
                row[name + "_flag_rate"] = float(flagged.mean())
            rows[case] = row
        all_routes = ROUTES + GATES
        output["seeds"][str(seed)] = {
            "risk_threshold": risk_threshold,
            "cases": rows,
            "all_fault_aggregate": {route: aggregate_cases(rows, CASES[1:], route) for route in all_routes},
            "held_out_aggregate": {route: aggregate_cases(rows, HELD_OUT, route) for route in all_routes},
        }
        clean = rows["normal"]
        print(f"Seed {seed}: clean full/dropout/neighbor "
              f"{clean['raw_full']['standardized_mse']:.4f}/"
              f"{clean['raw_target_dropout']['standardized_mse']:.4f}/"
              f"{clean['neighbor_only']['standardized_mse']:.4f}", flush=True)
        print(f"Seed {seed}: all-fault mean " + ", ".join(
            f"{route}={output['seeds'][str(seed)]['all_fault_aggregate'][route]['mean_mse']:.4f}"
            for route in all_routes), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Wrote one-time final test result: {args.output}")


if __name__ == "__main__":
    main()
