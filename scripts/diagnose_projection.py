"""Check shortcut removal and target retention of the Stage-1 projector."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from _project_root import setup, limit_batches

setup()

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage2_forecaster.patchtst_module import LatentPatchTST


def ridge_fit(features, targets, alpha=1.0):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    standardized = (x - mean) / scale
    design = np.column_stack((np.ones(len(x)), standardized))
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return mean, scale, weights


def ridge_mse(probe, features, targets):
    mean, scale, weights = probe
    x = (np.asarray(features) - mean) / scale
    prediction = np.column_stack((np.ones(len(x)), x)) @ weights
    return float(np.mean((prediction - np.asarray(targets)) ** 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(os.environ.get("FYP_CHECKPOINT_DIR", "checkpoints")))
    parser.add_argument("--output", type=Path, default=Path("runs/projection_diagnostic.json"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint_dir / "stage1_viae.pt", map_location=device)
    p = ckpt["intervention_projector"].to(device)
    viae = ActiveVIAE().to(device).eval()
    viae.load_state_dict(ckpt["viae_state_dict"])
    hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device).eval()
    hypernet.load_state_dict(ckpt["hypernet_state_dict"])
    forecaster = LatentPatchTST(seq_len=96, pred_len=96, d_inv=16, patch_len=16, stride=8, d_model=64).to(device).eval()
    forecaster.load_state_dict(torch.load(args.checkpoint_dir / "stage2_patchtst.pt", map_location=device))
    injector = build_shortcut_injector()
    with torch.no_grad():
        modulation = hypernet(torch.tensor([[1.0]], device=device))

    observations = {}
    for split in ("train", "val"):
        dataset = ETTh1Dataset(flag=split)
        if split == "val":
            start = len(dataset) // 2 + dataset.seq_len + dataset.pred_len
            dataset = Subset(dataset, range(start, len(dataset)))
        loader = DataLoader(dataset, batch_size=32, shuffle=False)
        raw_features, projected_features, targets = [], [], []
        input_before, input_after, forecast_before, forecast_after = [], [], [], []
        with torch.no_grad():
            for x, y, _ in limit_batches(loader):
                x = x.to(device)
                z_clean = viae.encode(x, modulation, deterministic=True)[0]
                z_id = viae.encode(injector.inject_shortcut(x), modulation, deterministic=True)[0]
                z_ood = viae.encode(injector.inject_shortcut(x, is_ood=True), modulation, deterministic=True)[0]
                pred_id, pred_ood = forecaster(z_id), forecaster(z_ood)
                delta_input = z_ood - z_id
                delta_forecast = pred_ood - pred_id
                input_before.append(delta_input.square().mean().item())
                input_after.append((delta_input @ p).square().mean().item())
                forecast_before.append(delta_forecast.square().mean().item())
                forecast_after.append((delta_forecast @ p).square().mean().item())
                feature = torch.cat((z_clean.mean(dim=1), z_clean[:, -1]), dim=-1)
                feature_p = torch.cat(((z_clean @ p).mean(dim=1), (z_clean @ p)[:, -1]), dim=-1)
                raw_features.extend(feature.cpu().numpy())
                projected_features.extend(feature_p.cpu().numpy())
                targets.extend(y[:, :, -1].mean(dim=1).numpy())
        observations[split] = {
            "raw_features": raw_features, "projected_features": projected_features, "targets": targets,
            "input_shift_energy_before": float(np.mean(input_before)),
            "input_shift_energy_after": float(np.mean(input_after)),
            "forecast_shift_energy_before": float(np.mean(forecast_before)),
            "forecast_shift_energy_after": float(np.mean(forecast_after)),
        }

    train, val = observations["train"], observations["val"]
    raw_probe = ridge_fit(train["raw_features"], train["targets"])
    projected_probe = ridge_fit(train["projected_features"], train["targets"])
    result = {
        "note": "Training-fitted mean-future-OT ridge probes; later validation evaluation. Shift energies measure ID-to-OOD latent changes, not forecast accuracy.",
        "validation_clean_ot_probe_mse_before": ridge_mse(raw_probe, val["raw_features"], val["targets"]),
        "validation_clean_ot_probe_mse_after": ridge_mse(projected_probe, val["projected_features"], val["targets"]),
        "validation_input_shift_energy_retained_percent": 100 * val["input_shift_energy_after"] / max(1e-12, val["input_shift_energy_before"]),
        "validation_forecast_shift_energy_retained_percent": 100 * val["forecast_shift_energy_after"] / max(1e-12, val["forecast_shift_energy_before"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
