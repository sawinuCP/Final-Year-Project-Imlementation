"""CPU-friendly transfer check on an existing representation-ablation checkpoint.

The model was trained with an ID replacement proxy. The inversion is a known
synthetic transfer; its training-pair projector is an informed oracle control.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _project_root import setup, limit_batches

setup()

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.evaluation.metrics import binary_detection_metrics
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage2_forecaster.patchtst_module import LatentPatchTST
from src.stage3_causal_guard.nullspace_patcher import NullSpacePatcher


def score(prediction, target):
    error = prediction[..., -1] - target[..., -1]
    return error.square().mean(dim=1).cpu()


def summarize(errors):
    values = torch.cat(errors)
    return {"windows": int(values.numel()), "ot_mse": float(values.mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/transfer_interventions.json"))
    parser.add_argument("--stride", type=int, default=16)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    record = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if record["variant"] != "current" or record["projection_mode"] != "pica":
        raise ValueError("Use the current PICA+consistency ablation checkpoint")
    viae = ActiveVIAE().to(device).eval()
    viae.load_state_dict(record["viae"])
    hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device).eval()
    hypernet.load_state_dict(record["hypernet"])
    forecaster = LatentPatchTST(seq_len=96, pred_len=96, d_inv=16, patch_len=16,
                                stride=8, d_model=64, dropout=0.15).to(device).eval()
    forecaster.load_state_dict(record["forecaster"])
    injector = build_shortcut_injector()
    if injector.cue_mode != "replace" or not injector.mask_target_history:
        raise ValueError("Use the replacement-proxy sensor-loss protocol")
    injector.shift_mode = "inversion"
    train = ETTh1Dataset(flag="train")
    val = ETTh1Dataset(flag="val")
    quarter, half = len(val) // 4, len(val) // 2
    gap = val.seq_len + val.pred_len
    threshold_loader = DataLoader(Subset(val, range(quarter)), batch_size=32)
    later_loader = DataLoader(Subset(val, range(half + gap, len(val))), batch_size=32)
    train_loader = DataLoader(Subset(train, range(0, len(train), args.stride)), batch_size=32)
    with torch.no_grad():
        normal_mod = hypernet(torch.tensor([[1.0]], device=device))
        tight_mod = hypernet(torch.tensor([[10.0]], device=device))

    # Calibrate the simple raw gate on ID only, using the earliest validation
    # quarter. The later evaluation is separated by a full window+horizon gap.
    threshold_scores = []
    for x, _, _ in limit_batches(threshold_loader):
        cue = injector.inject_shortcut(x.to(device))[..., injector.channel_idx]
        threshold_scores.extend((cue - cue.roll(1, dims=1)).square().mean(dim=1).cpu().tolist())
    threshold = float(np.quantile(threshold_scores, 0.95))

    train_id, train_shifted = [], []
    with torch.no_grad():
        for x, _, _ in limit_batches(train_loader):
            x = x.to(device)
            id_z = viae.encode(injector.inject_shortcut(x), normal_mod, deterministic=True)[0]
            shifted_z = viae.encode(injector.inject_shortcut(x, is_ood=True), normal_mod,
                                    deterministic=True)[0]
            train_id.append(forecaster(id_z).cpu())
            train_shifted.append(forecaster(shifted_z).cpu())
    projector = NullSpacePatcher().fit_from_interventions(torch.cat(train_id),
                                                           torch.cat(train_shifted), rank=1).to(device)
    NullSpacePatcher.validate_projection(projector)

    errors = {condition: {name: [] for name in ("base", "beta_only", "projection_only",
                                                  "beta_projection", "cue_zero", "raw_gate_cue_zero")}
              for condition in ("id", "shifted")}
    raw_scores = {condition: [] for condition in ("id", "shifted")}
    flag_counts = {condition: 0 for condition in ("id", "shifted")}
    with torch.no_grad():
        for x, y, _ in limit_batches(later_loader):
            x, y = x.to(device), y.to(device)
            for condition, shifted in (("id", False), ("shifted", True)):
                observed = injector.inject_shortcut(x, is_ood=shifted)
                cue = observed[..., injector.channel_idx]
                raw = (cue - cue.roll(1, dims=1)).square().mean(dim=1)
                mask = raw > threshold
                raw_scores[condition].extend(raw.cpu().tolist())
                flag_counts[condition] += int(mask.sum())
                z = viae.encode(observed, normal_mod, deterministic=True)[0]
                z_tight = viae.encode(observed, tight_mod, deterministic=True)[0]
                prediction = forecaster(z)
                prediction_tight = forecaster(z_tight)
                zero_view = observed.clone()
                zero_view[..., injector.channel_idx] = 0.0
                zero_z = viae.encode(zero_view, normal_mod, deterministic=True)[0]
                zero_forecast = viae.decode(forecaster(zero_z), None)
                base_forecast = viae.decode(prediction, None)
                gated = base_forecast.clone()
                gated[mask] = zero_forecast[mask]
                candidates = {
                    "base": base_forecast,
                    "beta_only": viae.decode(prediction_tight, None),
                    "projection_only": viae.decode(prediction @ projector, None),
                    "beta_projection": viae.decode(prediction_tight @ projector, None),
                    "cue_zero": zero_forecast,
                    "raw_gate_cue_zero": gated,
                }
                for name, forecast in candidates.items():
                    errors[condition][name].append(score(forecast, y))
    labels = [0] * len(raw_scores["id"]) + [1] * len(raw_scores["shifted"])
    output = {
        "split": "later_validation",
        "shift": "inversion transfer on circular-proxy-trained checkpoint",
        "projection_fit": f"rank-1 forecast-latent direction from training ID/inversion pairs, stride {args.stride}",
        "raw_gate_threshold": threshold,
        "raw_gate_detection": {
            **binary_detection_metrics(labels, raw_scores["id"] + raw_scores["shifted"]),
            "id_flag_percent": 100 * flag_counts["id"] / len(raw_scores["id"]),
            "shifted_flag_percent": 100 * flag_counts["shifted"] / len(raw_scores["shifted"]),
        },
        "conditions": {condition: {name: summarize(values) for name, values in candidates.items()}
                       for condition, candidates in errors.items()},
        "note": "Training-aware projection and a raw input detector are controls, not causal repair. The same inversion family has been explored previously, and these validation results are not a confirmatory test.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
