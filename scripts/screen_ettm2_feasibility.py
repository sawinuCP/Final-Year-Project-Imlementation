"""ETTm2 pilot: is target-sensor loss both damaging and recoverable?

This CPU ridge screen uses observed history only. The first validation segment
selects regularization; later validation assesses the fixed task. ETTm2 test
is deliberately untouched. Passing the screen motivates, but does not prove,
a new full neural-model experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

try:
    from _project_root import setup
except ModuleNotFoundError:
    from scripts._project_root import setup

setup()

import numpy as np
import yaml
from sklearn.linear_model import Ridge

from src.data_engine.dataset_loader import ETTh1Dataset


ROUTES = ("all", "target_history", "other_sensors")
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
RECENT_STEPS = 24
TRAIN_STRIDE = 4


def arrays(dataset, indices, route, fault="none"):
    """Build fixed-length history features and future target labels."""
    if route not in ROUTES:
        raise ValueError(route)
    if fault not in ("none", "target_zero", "target_gain_half", "target_offset_half"):
        raise ValueError(fault)
    target = dataset.target_idx
    if target < 0:
        raise ValueError("Target channel missing")
    x = np.stack([dataset.data_x[i + dataset.seq_len - RECENT_STEPS:
                                 i + dataset.seq_len].copy() for i in indices])
    y = np.stack([dataset.data_y[i + dataset.seq_len:
                                 i + dataset.seq_len + dataset.pred_len, target] for i in indices])
    if fault == "target_zero":
        x[..., target] = 0
    elif fault == "target_gain_half":
        x[..., target] *= 0.5
    elif fault == "target_offset_half":
        x[..., target] += 0.5
    if route == "target_history":
        x = x[..., [target]]
    elif route == "other_sensors":
        x = np.delete(x, target, axis=-1)
    return x.reshape(len(indices), -1), y


def mse(prediction, target):
    return float(np.mean((prediction - target) ** 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/data/ettm2.yaml"))
    parser.add_argument("--target", default=None)
    parser.add_argument("--output", type=Path, default=Path("runs/ettm2_feasibility.json"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["data"]
    target = args.target or cfg["target_col"]
    common = {"root_path": cfg["raw_path"], "data_url": cfg.get("data_url"),
              "size": (cfg["seq_len"], cfg["pred_len"]), "features": "M",
              "target": target, "split_policy": cfg["split_policy"]}
    train = ETTh1Dataset(flag="train", **common)
    val = ETTh1Dataset(flag="val", **common)
    if train.target_idx < 0:
        raise ValueError("Target channel missing")
    train_idx = range(0, len(train), TRAIN_STRIDE)
    quarter, half = len(val) // 4, len(val) // 2
    gap = val.seq_len + val.pred_len
    early_idx = range(quarter)
    later_idx = range(half + gap, len(val))
    results = {}
    for route in ROUTES:
        train_x, train_y = arrays(train, train_idx, route)
        early_x, early_y = arrays(val, early_idx, route)
        later_x, later_y = arrays(val, later_idx, route)
        candidates = [(alpha, Ridge(alpha=alpha, solver="cholesky").fit(train_x, train_y))
                      for alpha in ALPHAS]
        alpha, model = min(candidates, key=lambda item: mse(item[1].predict(early_x), early_y))
        row = {"selected_alpha": alpha, "id_target_mse": mse(model.predict(later_x), later_y)}
        if route == "all":
            for fault in ("target_zero", "target_gain_half", "target_offset_half"):
                changed_x, changed_y = arrays(val, later_idx, route, fault)
                row[fault + "_target_mse"] = mse(model.predict(changed_x), changed_y)
        results[route] = row
    _, later_target = arrays(val, later_idx, "target_history")
    constant = mse(np.zeros_like(later_target), later_target)
    recoverability_ratio = results["other_sensors"]["id_target_mse"] / constant
    damage_ratio = results["all"]["target_zero_target_mse"] / results["all"]["id_target_mse"]
    result = {
        "dataset": cfg["name"], "target": target,
        "data_sha256": hashlib.sha256(Path(cfg["raw_path"]).read_bytes()).hexdigest(),
        "split_policy": cfg["split_policy"], "lookback": val.seq_len, "horizon": val.pred_len,
        "recent_feature_steps": RECENT_STEPS, "train_stride": TRAIN_STRIDE,
        "train_windows": len(train_idx), "early_validation_windows": len(early_idx),
        "later_validation_windows": len(later_idx), "test_used": False,
        "constant_zero_target_mse": constant, "results": results,
        "other_sensors_vs_constant_ratio": recoverability_ratio,
        "all_model_target_outage_vs_id_ratio": damage_ratio,
        "screen_criteria_fixed_before_run": {
            "recoverable": "other-sensor target MSE <= 0.8 * constant-zero target MSE",
            "damaging": "all-input model target MSE with target history zeroed >= 1.25 * ID target MSE",
        },
        "screen_passes": bool(recoverability_ratio <= 0.8 and damage_ratio >= 1.25),
        "note": "Ridge feasibility pilot only. Other-sensor recovery under this model does not establish neural repair. Faults alter observed target history, never future targets. The dataset test split was not used.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
