"""Paired, deterministic forecast sensitivity to a synthetic proxy sensor.

This is an observational stress diagnostic, not proof of causal invariance.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from _project_root import setup, limit_batches
except ModuleNotFoundError:  # imported by the test suite from the repo root
    from scripts._project_root import setup, limit_batches

setup()

import torch
from torch.utils.data import DataLoader, Subset

from src.baselines.cross_channel_mlp import CrossChannelMLP
from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage2_forecaster.patchtst_module import LatentPatchTST


def paired_summary(reference, candidate, target):
    """Compare the same windows and future labels under two input views."""
    base_error = (reference[..., -1] - target[..., -1]).square().mean(dim=1)
    candidate_error = (candidate[..., -1] - target[..., -1]).square().mean(dim=1)
    delta = (candidate[..., -1] - reference[..., -1]).square().mean(dim=1)
    return {
        "windows": int(base_error.numel()),
        "reference_ot_mse": float(base_error.mean()),
        "candidate_ot_mse": float(candidate_error.mean()),
        "ot_mse_change_percent": float(100 * (candidate_error.mean() / base_error.mean() - 1)),
        "forecast_ot_rms_change": float(delta.mean().sqrt()),
        "forecast_ot_mean_absolute_change": float((candidate[..., -1] - reference[..., -1]).abs().mean()),
        "changed_window_percent": float(100 * (delta > 1e-10).float().mean()),
        "improved_window_percent": float(100 * (candidate_error < base_error).float().mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(os.environ.get("FYP_CHECKPOINT_DIR", "checkpoints")))
    parser.add_argument("--output", type=Path, default=Path("runs/cue_dependence.json"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint_dir / "stage1_viae.pt", map_location=device)
    viae = ActiveVIAE().to(device).eval()
    viae.load_state_dict(checkpoint["viae_state_dict"])
    hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device).eval()
    hypernet.load_state_dict(checkpoint["hypernet_state_dict"])
    forecaster = LatentPatchTST(seq_len=96, pred_len=96, d_inv=16, patch_len=16, stride=8, d_model=64).to(device).eval()
    forecaster.load_state_dict(torch.load(args.checkpoint_dir / "stage2_patchtst.pt", map_location=device))
    mixing = CrossChannelMLP(seq_len=96, pred_len=96, channels=7).to(device).eval()
    mixing.load_state_dict(torch.load(args.checkpoint_dir / "baselines/cross_channel_mlp.pt", map_location=device))
    injector = build_shortcut_injector()
    with torch.no_grad():
        modulation = hypernet(torch.tensor([[1.0]], device=device))

    dataset = ETTh1Dataset(flag="val")
    start = len(dataset) // 2 + dataset.seq_len + dataset.pred_len
    loader = DataLoader(Subset(dataset, range(start, len(dataset))), batch_size=32, shuffle=False)
    saved = {name: [] for name in ("target", "proposed_id", "proposed_shifted", "proposed_no_cue",
                                   "mixing_id", "mixing_shifted", "mixing_no_cue")}
    latent_delta, latent_energy = [], []
    with torch.no_grad():
        for x, y, _ in limit_batches(loader):
            x, y = x.to(device), y.to(device)
            id_x = injector.inject_shortcut(x)
            shifted_x = injector.inject_shortcut(x, is_ood=True)
            # The absent-sensor view uses the same masked OT history as the
            # two injected views. Zero is a fixed, predeclared cue value.
            no_cue_x = id_x.clone()
            no_cue_x[..., injector.channel_idx] = 0.0
            for name, view in (("id", id_x), ("shifted", shifted_x), ("no_cue", no_cue_x)):
                z = viae.encode(view, modulation, deterministic=True)[0]
                saved[f"proposed_{name}"].append(viae.decode(forecaster(z), None).cpu())
                saved[f"mixing_{name}"].append(mixing(view).cpu())
                if name == "id":
                    z_id = z
                elif name == "shifted":
                    latent_delta.append((z - z_id).square().mean(dim=(1, 2)).cpu())
                    latent_energy.append(z_id.square().mean(dim=(1, 2)).cpu())
            saved["target"].append(y.cpu())
    all_data = {name: torch.cat(chunks) for name, chunks in saved.items()}
    target = all_data["target"]
    models = {}
    for model in ("proposed", "mixing"):
        id_pred = all_data[f"{model}_id"]
        models[model] = {
            "shifted_vs_id": paired_summary(id_pred, all_data[f"{model}_shifted"], target),
            "no_cue_vs_id": paired_summary(id_pred, all_data[f"{model}_no_cue"], target),
        }
    output = {
        "split": "later_validation",
        "sensor_loss": injector.mask_target_history,
        "shift_mode": injector.shift_mode,
        "cue_mode": injector.cue_mode,
        "shift_steps": injector.circular_shift_steps,
        "zero_cue_interpretation": "A fixed absent-proxy intervention, not a realistic imputation or a retrained missing-sensor model.",
        "models": models,
        "proposed_invariant_latent": {
            "id_mean_square": float(torch.cat(latent_energy).mean()),
            "shift_rms_change": float(torch.cat(latent_delta).mean().sqrt()),
        },
        "note": "Same checkpoint, windows, future targets and deterministic forecast path. The shift was chosen during development; results are exploratory. Small forecast change does not establish causal disentanglement.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
