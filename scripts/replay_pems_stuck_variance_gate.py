"""Replay a simple history-variance gate on saved PEMS-BAY route checkpoints.

This is an exploratory development diagnostic on the selected artificial
stuck-at-first fault. It does not evaluate the sealed test period.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

try:
    from run_pems_bay_routes import load_fixed_task, model_for, predict
    from screen_metr_la_faults import apply_fault
    from screen_metr_la_feasibility import LOOKBACK, score
except ModuleNotFoundError:
    from scripts.run_pems_bay_routes import load_fixed_task, model_for, predict
    from scripts.screen_metr_la_faults import apply_fault
    from scripts.screen_metr_la_feasibility import LOOKBACK, score


def target_history_variance(x: np.ndarray, channels: int) -> np.ndarray:
    return np.var(x.reshape(-1, LOOKBACK, channels)[:, :, 0], axis=1)


def load_model(archive: zipfile.ZipFile, seed: int, route: str, channels: int) -> torch.nn.Module:
    name = f"runs/pems_bay_study/seed_{seed}/{route}.pt"
    checkpoint = torch.load(io.BytesIO(archive.read(name)), map_location="cpu", weights_only=True)
    if checkpoint.get("seed") != seed or checkpoint.get("route") != route:
        raise ValueError(f"Checkpoint identity mismatch: {name}")
    model = model_for(route, channels)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/PEMS-BAY.csv"))
    parser.add_argument("--feasibility", type=Path, default=Path("runs/pems_bay_feasibility.json"))
    parser.add_argument("--fault-screen", type=Path, default=Path("runs/pems_bay_fault_screen.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/pems_bay_variance_gate.json"))
    args = parser.parse_args()
    groups, target_std, selected, feasible, _ = load_fixed_task(
        args.csv, args.feasibility, args.fault_screen)
    channels = 1 + len(selected["neighbors"])
    early_x, _ = groups["early"]
    later_x, later_y = groups["later"]
    fault_x = apply_fault(later_x, "stuck_at_first", target_std, channels)
    # This rule and 1% early-normal quantile are fixed before this script's
    # later-validation replay. The broad idea had already seen later results.
    threshold = float(np.quantile(target_history_variance(early_x, channels), 0.01))
    normal_variance = target_history_variance(later_x, channels)
    fault_variance = target_history_variance(fault_x, channels)
    normal_flags = normal_variance < threshold
    fault_flags = fault_variance < threshold
    output = {"dataset": "PEMS-BAY", "target": selected["target"],
              "fault": "stuck_at_first", "source_csv_sha256": feasible["csv_sha256"],
              "rule": "flag target-history variance below early-normal 1st percentile",
              "threshold": threshold,
              "normal_flag_rate": float(normal_flags.mean()),
              "fault_flag_rate": float(fault_flags.mean()),
              "auroc": float(roc_auc_score(
                  np.r_[np.zeros(len(normal_variance)), np.ones(len(fault_variance))],
                  np.r_[-normal_variance, -fault_variance])),
              "seeds": {},
              "note": "Exploratory selected-fault development diagnostic; later validation has influenced the routing idea. No test result or causal repair claim."}
    with zipfile.ZipFile(args.archive) as archive:
        if archive.testzip() is not None:
            raise ValueError("Damaged results ZIP")
        prefix = "runs/pems_bay_study/"
        manifest = json.loads(archive.read(prefix + "manifest.json"))
        bundled_screen = json.loads(archive.read(prefix + "feasibility.json"))
        if (manifest.get("quick_smoke_only") or manifest.get("test_period_scored")
                or manifest.get("screen_target") != selected["target"]
                or manifest.get("screen_fault") != "stuck_at_first"
                or bundled_screen.get("csv_sha256") != feasible["csv_sha256"]):
            raise ValueError("Archive does not match the fixed full PEMS-BAY study")
        output["source_git_commit"] = manifest["git_commit"]
        for seed in manifest["seeds"]:
            full = load_model(archive, seed, "raw_full", channels)
            other = load_model(archive, seed, "neighbor_only", channels)
            full_normal = predict(full, later_x, "raw_full", channels, torch.device("cpu"), 128)
            full_fault = predict(full, fault_x, "raw_full", channels, torch.device("cpu"), 128)
            neighbor = predict(other, later_x, "neighbor_only", channels, torch.device("cpu"), 128)
            gated_normal = np.where(normal_flags[:, None], neighbor, full_normal)
            gated_fault = np.where(fault_flags[:, None], neighbor, full_fault)
            output["seeds"][str(seed)] = {
                "full_normal": score(later_y, full_normal, target_std),
                "full_fault": score(later_y, full_fault, target_std),
                "neighbor": score(later_y, neighbor, target_std),
                "gated_normal": score(later_y, gated_normal, target_std),
                "gated_fault": score(later_y, gated_fault, target_std),
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
