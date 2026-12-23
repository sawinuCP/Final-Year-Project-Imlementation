"""Predeclared real-sensor input faults and simple traffic controls.

Only the early validation segment chooses the first damaging fault in a fixed
order. A separated later validation segment audits that one choice. No test
period or future target is used in the fault, detector or threshold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

try:
    from screen_metr_la_feasibility import (
        ALPHA, HORIZON, LOOKBACK, TRAIN_FRACTION, VALIDATION_FRACTION,
        causal_fill, score, sha256, windows,
    )
except ModuleNotFoundError:
    from scripts.screen_metr_la_feasibility import (
        ALPHA, HORIZON, LOOKBACK, TRAIN_FRACTION, VALIDATION_FRACTION,
        causal_fill, score, sha256, windows,
    )


FAULTS = ("lag_2_steps", "offset_plus_5_mph", "stuck_at_first")
DAMAGE_RATIO_MIN = 1.5
DETECTOR_ID_QUANTILE = 0.99


def apply_fault(features: np.ndarray, kind: str, target_std: float, channels: int) -> np.ndarray:
    view = features.copy().reshape(len(features), LOOKBACK, channels)
    target = view[:, :, 0].copy()
    if kind == "lag_2_steps":
        view[:, 2:, 0] = target[:, :-2]
        view[:, :2, 0] = target[:, :1]
    elif kind == "offset_plus_5_mph":
        view[:, :, 0] += 5.0 / target_std
    elif kind == "stuck_at_first":
        view[:, :, 0] = target[:, :1]
    else:
        raise ValueError(f"Unknown fault: {kind}")
    return view.reshape(features.shape)


def features_by_route(x: np.ndarray, channel_count: int) -> tuple[np.ndarray, np.ndarray]:
    return x, x.reshape(len(x), LOOKBACK, channel_count)[:, :, 1:].reshape(len(x), -1)


def detector_score(detector: Ridge, x: np.ndarray, channel_count: int) -> np.ndarray:
    full, other = features_by_route(x, channel_count)
    target_history = full.reshape(len(full), LOOKBACK, channel_count)[:, :, 0]
    estimate = detector.predict(other)
    return np.mean((target_history - estimate) ** 2, axis=1)


def evaluate(x, y, fault, target_std, channel_count, full_model, other_model, detector, threshold):
    changed = apply_fault(x, fault, target_std, channel_count)
    _, other = features_by_route(x, channel_count)
    full_pred = full_model.predict(changed)
    other_pred = other_model.predict(other)
    id_pred = full_model.predict(x)
    id_scores = detector_score(detector, x, channel_count)
    fault_scores = detector_score(detector, changed, channel_count)
    id_flags = id_scores > threshold
    fault_flags = fault_scores > threshold
    gated_id = np.where(id_flags[:, None], other_pred, id_pred)
    gated_fault = np.where(fault_flags[:, None], other_pred, full_pred)
    return {
        "full_id": score(y, id_pred, target_std),
        "full_fault": score(y, full_pred, target_std),
        "other_sensors": score(y, other_pred, target_std),
        "gated_id": score(y, gated_id, target_std),
        "gated_fault": score(y, gated_fault, target_std),
        "id_flag_rate": float(id_flags.mean()),
        "fault_flag_rate": float(fault_flags.mean()),
        "fault_auroc": float(roc_auc_score(
            np.r_[np.zeros(len(id_scores)), np.ones(len(fault_scores))],
            np.r_[id_scores, fault_scores])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("data/raw/METR-LA.csv"))
    parser.add_argument("--feasibility", type=Path, default=Path("runs/metr_la_feasibility.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/metr_la_fault_screen.json"))
    parser.add_argument("--dataset-name", choices=("METR-LA", "PEMS-BAY"), default="METR-LA")
    args = parser.parse_args()
    feasible = json.loads(args.feasibility.read_text(encoding="utf-8"))
    if (feasible.get("selected_target") is None or feasible["csv_sha256"] != sha256(args.csv)
            or feasible.get("dataset") != args.dataset_name):
        raise ValueError("Need a passing, matching traffic feasibility screen")
    chosen = next(r for r in feasible["candidates"] if r["target"] == feasible["selected_target"])
    frame = pd.read_csv(args.csv)
    sensor_ids = [str(c) for c in frame.columns[1:]]
    raw_all = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    train_end = int(len(raw_all) * TRAIN_FRACTION)
    val_end = int(len(raw_all) * (TRAIN_FRACTION + VALIDATION_FRACTION))
    raw = raw_all[:val_end]  # test period stays sealed
    data, _, std = causal_fill(raw, train_end)
    target = sensor_ids.index(chosen["target"])
    neighbors = [sensor_ids.index(name) for name in chosen["neighbors"]]
    channel_count = 1 + len(neighbors)
    train = windows(data, raw[:, target], target, neighbors, LOOKBACK, train_end)
    early_end = train_end + (val_end - train_end) // 2
    early = windows(data, raw[:, target], target, neighbors, train_end, early_end)
    later_start = early_end + LOOKBACK + HORIZON
    _, train_other = features_by_route(train[0], channel_count)
    full_model = Ridge(alpha=ALPHA).fit(*train)
    other_model = Ridge(alpha=ALPHA).fit(train_other, train[1])
    target_history = train[0].reshape(len(train[0]), LOOKBACK, channel_count)[:, :, 0]
    detector = Ridge(alpha=ALPHA).fit(train_other, target_history)
    threshold = float(np.quantile(detector_score(detector, early[0], channel_count), DETECTOR_ID_QUANTILE))
    early_results = {kind: evaluate(*early, kind, float(std[target]), channel_count,
                                    full_model, other_model, detector, threshold) for kind in FAULTS}
    selected_fault = next((kind for kind in FAULTS if
                           early_results[kind]["full_fault"]["standardized_mse"] >=
                           DAMAGE_RATIO_MIN * early_results[kind]["full_id"]["standardized_mse"]), None)
    later_results = None
    later_damage_ratio = None
    later_damage_passes = None
    if selected_fault is not None:
        later = windows(data, raw[:, target], target, neighbors, later_start, val_end)
        later_results = evaluate(*later, selected_fault, float(std[target]), channel_count,
                                 full_model, other_model, detector, threshold)
        later_damage_ratio = (later_results["full_fault"]["standardized_mse"] /
                              later_results["full_id"]["standardized_mse"])
        later_damage_passes = bool(later_damage_ratio >= DAMAGE_RATIO_MIN)
    output = {"dataset": args.dataset_name,
              "target": chosen["target"], "neighbors": chosen["neighbors"],
              "source_csv_sha256": feasible["csv_sha256"],
              "fault_order": FAULTS, "damage_ratio_min": DAMAGE_RATIO_MIN,
              "detector": "train-fitted ridge predicts historical target from six neighbors; mean squared residual per window",
              "detector_threshold": threshold,
              "threshold_selection": "99th percentile of early ID validation only",
              "early_results": early_results, "selected_fault": selected_fault,
              "selected_later": later_results, "selected_later_damage_ratio": later_damage_ratio,
              "selected_later_damage_passes": later_damage_passes,
              "note": "Artificial faults on real traffic observations. Fault family chosen by early validation damage only in a fixed order; later validation is audited once. Raw detector and fallback are strong controls. No test period or future label enters input transformations or threshold selection."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"selected_fault": selected_fault, "early_damage": {
        kind: round(row["full_fault"]["standardized_mse"] / row["full_id"]["standardized_mse"], 3)
        for kind, row in early_results.items()}, "selected_later": later_results}, indent=2))


if __name__ == "__main__":
    main()
