"""CPU replay of a raw sensor-consistency detector and forecast fallback.

The synthetic control defines HULL and MUFL as redundant measurements of the
same state as OT. The detector uses only observed history and an ID-calibrated
threshold; no future target or shifted validation labels select its threshold.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from _project_root import research_dataset_kwargs, setup
except ModuleNotFoundError:
    from scripts._project_root import research_dataset_kwargs, setup

setup()

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset

from src.baselines.cross_channel_mlp import CrossChannelMLP
from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector


def consistency_score(view: torch.Tensor, proxy_idx: int) -> torch.Tensor:
    """Within-window correlation of proxy with two known redundant sensors."""
    proxy = view[..., proxy_idx]
    redundant = (view[..., 1] + view[..., 2]) / 2
    a = proxy - proxy.mean(dim=1, keepdim=True)
    b = redundant - redundant.mean(dim=1, keepdim=True)
    return (a * b).mean(dim=1) / (a.square().mean(dim=1).sqrt() * b.square().mean(dim=1).sqrt() + 1e-8)


def load_model(path: Path, route: str, seed: int, device: torch.device):
    record = torch.load(path, map_location=device, weights_only=True)
    if record.get("route") != route or record.get("seed") != seed:
        raise ValueError(f"Checkpoint mismatch: {path}")
    model = CrossChannelMLP().to(device).eval()
    model.load_state_dict(record["model"])
    return model


def evaluate(loader, injector, proxy_model, sensor_model, threshold, device, shifted):
    scores, errors, proxy_errors, sensor_errors, flags = [], [], [], [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            view = injector.inject_shortcut(x, is_ood=shifted)
            score = consistency_score(view, injector.channel_idx)
            flag = score < threshold
            sensor_view = view.clone()
            sensor_view[..., injector.channel_idx] = 0
            proxy_pred = proxy_model(view)[..., injector.target_idx]
            sensor_pred = sensor_model(sensor_view)[..., injector.target_idx]
            prediction = torch.where(flag[:, None], sensor_pred, proxy_pred)
            target = y[..., injector.target_idx]
            scores.append(score.cpu().numpy())
            flags.append(flag.cpu().numpy())
            errors.append((prediction - target).cpu().numpy())
            proxy_errors.append((proxy_pred - target).cpu().numpy())
            sensor_errors.append((sensor_pred - target).cpu().numpy())
    flat = lambda pieces: np.concatenate(pieces).reshape(-1)
    e, pe, se, f = map(flat, (errors, proxy_errors, sensor_errors, flags))
    return {"score": flat(scores), "flag_rate": float(f.mean()),
            "gated_ot_mse": float(np.mean(e**2)), "gated_ot_mae": float(np.mean(np.abs(e))),
            "proxy_ot_mse": float(np.mean(pe**2)), "sensor_ot_mse": float(np.mean(se**2)),
            "windows": len(f)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/redundant_sensor_control.yaml"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(FYP_DATA_CONFIG=str(args.data_config), FYP_SENSOR_LOSS="1",
                      FYP_CUE_MODE="replace", FYP_SHIFT_MODE="inversion")
    injector = build_shortcut_injector()
    if injector.channel_idx != 0 or injector.target_idx != -1:
        raise ValueError("This control is specific to proxy channel 0 and OT channel -1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proxy_model = load_model(args.checkpoint_dir / "raw_proxy.pt", "raw_proxy", args.seed, device)
    sensor_model = load_model(args.checkpoint_dir / "raw_sensors.pt", "raw_sensors", args.seed, device)
    kwargs = research_dataset_kwargs()
    val = ETTh1Dataset(flag="val", **kwargs)
    early_end = len(val) // 2
    later_start = early_end + val.seq_len + val.pred_len
    early = DataLoader(Subset(val, range(early_end)), batch_size=64)
    later = DataLoader(Subset(val, range(later_start, len(val))), batch_size=64)
    calibration = []
    with torch.no_grad():
        for x, _, _ in early:
            view = injector.inject_shortcut(x.to(device))
            calibration.append(consistency_score(view, injector.channel_idx).cpu().numpy())
    threshold = float(np.quantile(np.concatenate(calibration), 0.01))
    normal = evaluate(later, injector, proxy_model, sensor_model, threshold, device, False)
    shifted = evaluate(later, injector, proxy_model, sensor_model, threshold, device, True)
    auroc = float(roc_auc_score(
        np.r_[np.zeros(len(normal["score"])), np.ones(len(shifted["score"]))],
        np.r_[-normal["score"], -shifted["score"]]))
    for row in (normal, shifted):
        row.pop("score")
    output = {"seed": args.seed, "split": "later validation after lookback+horizon gap",
              "calibration": "1% lower-tail threshold on early ID validation only",
              "threshold": threshold, "auroc": auroc, "id": normal, "inversion": shifted,
              "note": "Synthetic positive control with known redundant channels 1 and 2. This input-only detector and raw-sensor fallback are simple controls, not a causal repair. No future target or test data are used in detection or threshold selection."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
