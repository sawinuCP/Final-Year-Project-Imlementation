"""Paired validation ablations of beta and latent projection, with no model tuning."""

from __future__ import annotations

import argparse
import json
import os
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
from src.stage3_causal_guard.nullspace_patcher import NullSpacePatcher


def per_window_ot_mse(prediction, target):
    return (prediction[..., -1] - target[..., -1]).square().mean(dim=1)


def summarize(base, candidate):
    base, candidate = torch.cat(base), torch.cat(candidate)
    return {
        "windows": int(base.numel()),
        "base_ot_mse": float(base.mean()),
        "candidate_ot_mse": float(candidate.mean()),
        "ot_mse_change_percent": float(100 * (candidate.mean() / base.mean() - 1)),
        "improved_window_percent": float(100 * (candidate < base).float().mean()),
        "worsened_window_percent": float(100 * (candidate > base).float().mean()),
        "median_window_mse_change": float((candidate - base).median()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(os.environ.get("FYP_CHECKPOINT_DIR", "checkpoints")))
    parser.add_argument("--output", type=Path, default=Path("runs/intervention_comparison.json"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint_dir / "stage1_viae.pt", map_location=device)
    projector = checkpoint["intervention_projector"].to(device)
    viae = ActiveVIAE().to(device).eval()
    viae.load_state_dict(checkpoint["viae_state_dict"])
    hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device).eval()
    hypernet.load_state_dict(checkpoint["hypernet_state_dict"])
    forecaster = LatentPatchTST(seq_len=96, pred_len=96, d_inv=16, patch_len=16, stride=8, d_model=64).to(device).eval()
    forecaster.load_state_dict(torch.load(args.checkpoint_dir / "stage2_patchtst.pt", map_location=device))
    injector = build_shortcut_injector()
    with torch.no_grad():
        modulation_normal = hypernet(torch.tensor([[1.0]], device=device))
        modulation_tight = hypernet(torch.tensor([[10.0]], device=device))

    # Upper bound on direction choice: learn where the *forecaster output*
    # changes under a known, paired synthetic shift. Training windows only.
    train_loader = DataLoader(ETTh1Dataset(flag="train"), batch_size=32, shuffle=False)
    forecast_id, forecast_shifted = [], []
    with torch.no_grad():
        for x, _, _ in limit_batches(train_loader):
            x = x.to(device)
            z_id = viae.encode(injector.inject_shortcut(x), modulation_normal, deterministic=True)[0]
            z_shifted = viae.encode(injector.inject_shortcut(x, is_ood=True), modulation_normal, deterministic=True)[0]
            forecast_id.append(forecaster(z_id).cpu())
            forecast_shifted.append(forecaster(z_shifted).cpu())
    shift_projector = NullSpacePatcher().fit_from_interventions(
        torch.cat(forecast_id), torch.cat(forecast_shifted), rank=1
    ).to(device)
    torch.save({"projector": shift_projector.cpu(),
                "sensor_loss": os.environ.get("FYP_SENSOR_LOSS", "0") == "1",
                "shift_mode": os.environ.get("FYP_SHIFT_MODE", "inversion"),
                "cue_mode": os.environ.get("FYP_CUE_MODE", "add"),
                "shift_steps": int(os.environ.get("FYP_CIRCULAR_SHIFT_STEPS", "48"))},
               args.checkpoint_dir / "training_shift_projector.pt")

    dataset = ETTh1Dataset(flag="val")
    start = len(dataset) // 2 + dataset.seq_len + dataset.pred_len
    loader = DataLoader(Subset(dataset, range(start, len(dataset))), batch_size=32, shuffle=False)
    results = {}
    for condition, shifted in (("id", False), ("shifted", True)):
        errors = {name: [] for name in ("base", "beta_only", "project_only", "beta_project", "shift_project_only", "beta_shift_project")}
        with torch.no_grad():
            for x, y, _ in limit_batches(loader):
                x, y = injector.inject_shortcut(x.to(device), is_ood=shifted), y.to(device)
                z = viae.encode(x, modulation_normal, deterministic=True)[0]
                z_tight = viae.encode(x, modulation_tight, deterministic=True)[0]
                pred, pred_tight = forecaster(z), forecaster(z_tight)
                latent = {
                    "base": pred,
                    "beta_only": pred_tight,
                    "project_only": pred @ projector,
                    "beta_project": pred_tight @ projector,
                    "shift_project_only": pred @ shift_projector,
                    "beta_shift_project": pred_tight @ shift_projector,
                }
                for name, z_pred in latent.items():
                    errors[name].append(per_window_ot_mse(viae.decode(z_pred, None), y).cpu())
        results[condition] = {name: summarize(errors["base"], errors[name])
                              for name in errors if name != "base"}

    output = {
        "note": "Deterministic paired ablation. The shift projector uses training-only synthetic ID/shifted forecast pairs; it is an informed direction upper bound, not a deployable causal oracle. Validation remains exploratory.",
        "quick_smoke_only": bool(os.environ.get("FYP_MAX_BATCHES")),
        "conditions": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
