"""Inspect latent scale and temporal variation in matched ablation checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _project_root import setup, limit_batches

setup()

import torch
from torch.utils.data import DataLoader, Subset

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage2_forecaster.patchtst_module import LatentPatchTST


def inspect(record, loader, injector, device):
    viae = ActiveVIAE(projection_mode=record["projection_mode"]).to(device).eval()
    viae.load_state_dict(record["viae"])
    hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device).eval()
    hypernet.load_state_dict(record["hypernet"])
    forecaster = LatentPatchTST(seq_len=96, pred_len=96, d_inv=16, patch_len=16,
                                stride=8, d_model=64, dropout=0.15).to(device).eval()
    forecaster.load_state_dict(record["forecaster"])
    sums = {name: 0.0 for name in ("past_inv_square", "past_e_square", "future_inv_square",
                                   "predicted_inv_square", "latent_prediction_error_square",
                                   "past_inv_temporal_diff_square", "ot_error_square")}
    windows = 0
    with torch.no_grad():
        modulation = hypernet(torch.tensor([[1.0]], device=device))
        for x, y, _ in limit_batches(loader):
            x, y = x.to(device), y.to(device)
            observed = injector.inject_shortcut(x)
            z_x, _, _, z_e, _, _ = viae.encode(observed, modulation, deterministic=True)
            z_y = viae.encode(y, modulation, deterministic=True)[0]
            pred_z = forecaster(z_x)
            forecast = viae.decode(pred_z, None)
            values = {
                "past_inv_square": z_x.square().mean(),
                "past_e_square": z_e.square().mean(),
                "future_inv_square": z_y.square().mean(),
                "predicted_inv_square": pred_z.square().mean(),
                "latent_prediction_error_square": (pred_z - z_y).square().mean(),
                "past_inv_temporal_diff_square": (z_x[:, 1:] - z_x[:, :-1]).square().mean(),
                "ot_error_square": (forecast[..., -1] - y[..., -1]).square().mean(),
            }
            for name, value in values.items():
                sums[name] += value.item() * x.shape[0]
            windows += x.shape[0]
    return {"windows": windows, **{name.replace("square", "rms"): (total / windows) ** 0.5
                                  for name, total in sums.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/representation_states.json"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    injector = build_shortcut_injector()
    if injector.cue_mode != "replace" or not injector.mask_target_history:
        raise ValueError("Use the replacement-proxy sensor-loss protocol")
    dataset = ETTh1Dataset(flag="val")
    start = len(dataset) // 2 + dataset.seq_len + dataset.pred_len
    loader = DataLoader(Subset(dataset, range(start, len(dataset))), batch_size=32)
    results = {}
    for name in ("current", "no_pica", "no_consistency"):
        record = torch.load(args.checkpoint_dir / f"{name}.pt", map_location=device, weights_only=True)
        if record["variant"] != name:
            raise ValueError(f"Checkpoint variant mismatch for {name}")
        results[name] = inspect(record, loader, injector, device)
    output = {
        "split": "later_validation",
        "results": results,
        "note": "RMS latent scales and temporal steps are descriptive. A large scale or prediction error may explain an ablation failure but does not identify a causal mechanism.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
