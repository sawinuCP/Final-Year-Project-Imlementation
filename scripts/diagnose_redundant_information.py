"""Read-only target-information audit of saved representation checkpoints.

This is a cheap diagnostic, not a full-horizon forecasting or causal test.
Ridge probes predict the mean future OT from pooled observed-history features.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from _project_root import research_dataset_kwargs, setup

setup()

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE


def pooled(z: torch.Tensor) -> np.ndarray:
    recent = z[:, -24:, :]
    return torch.cat((recent.mean(dim=1), recent[:, -1, :]), dim=1).cpu().numpy()


def encode_features(record: dict, loader: DataLoader, injector, device: torch.device) -> tuple[dict, np.ndarray]:
    viae = ActiveVIAE(projection_mode=record["projection_mode"]).to(device).eval()
    viae.load_state_dict(record["viae"])
    hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device).eval()
    hypernet.load_state_dict(record["hypernet"])
    features = {"z_inv": [], "z_e": [], "other_sensors": []}
    labels = []
    with torch.no_grad():
        modulation = hypernet(torch.tensor([[1.0]], device=device))
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            observed = injector.inject_shortcut(x)
            z_inv, _, _, z_e, _, _ = viae.encode(observed, modulation, deterministic=True)
            features["z_inv"].append(pooled(z_inv))
            features["z_e"].append(pooled(z_e))
            # Remove the proxy and hidden OT from this simple input control.
            other = observed.clone()
            other[..., injector.channel_idx] = 0
            other[..., injector.target_idx] = 0
            features["other_sensors"].append(pooled(other))
            labels.append(y[..., injector.target_idx].mean(dim=1).cpu().numpy())
    return {name: np.concatenate(parts).astype(np.float64) for name, parts in features.items()}, np.concatenate(labels).astype(np.float64)


def ridge_score(train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray, alpha: float = 10.0) -> dict:
    mean, scale = train_x.mean(0), train_x.std(0)
    scale[scale < 1e-8] = 1.0
    a = (train_x - mean) / scale
    b = (val_x - mean) / scale
    target_mean = train_y.mean()
    weights = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (train_y - target_mean))
    return {"train_mse": float(np.mean((a @ weights + target_mean - train_y) ** 2)),
            "later_val_mse": float(np.mean((b @ weights + target_mean - val_y) ** 2)),
            "features": int(a.shape[1])}


def projection_audit(record: dict, train_dataset: ETTh1Dataset, target_idx: int) -> dict | None:
    if record["projection_mode"] != "pica":
        return None
    u = record["viae"]["pica.u_spur"].cpu().numpy().reshape(-1)
    x = train_dataset.data_x.astype(np.float64)
    removed = x @ u
    projected_target = x[:, target_idx] - removed * u[target_idx]
    return {"removed_axis": u.tolist(),
            "removed_score_target_correlation": float(np.corrcoef(removed, x[:, target_idx])[0, 1]),
            "projected_target_variance_fraction": float(np.var(projected_target) / np.var(x[:, target_idx])),
            "note": "Clean training data; covariance-direction diagnostic, not causal identification."}


def oracle_decoder_audit(record: dict, loader: DataLoader, target_idx: int, device: torch.device) -> dict:
    """Can true future latents reconstruct the clean forecast target?"""
    viae = ActiveVIAE(projection_mode=record["projection_mode"]).to(device).eval()
    viae.load_state_dict(record["viae"])
    hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device).eval()
    hypernet.load_state_dict(record["hypernet"])
    inv_error, both_error, count = 0.0, 0.0, 0
    with torch.no_grad():
        modulation = hypernet(torch.tensor([[1.0]], device=device))
        for _, y, _ in loader:
            y = y.to(device)
            z_inv, _, _, z_e, _, _ = viae.encode(y, modulation, deterministic=True)
            inv = viae.decode(z_inv, None)[..., target_idx]
            both = viae.decode(z_inv, z_e)[..., target_idx]
            target = y[..., target_idx]
            inv_error += (inv - target).square().sum().item()
            both_error += (both - target).square().sum().item()
            count += target.numel()
    return {"inv_only_ot_mse": inv_error / count, "inv_plus_e_ot_mse": both_error / count,
            "note": "Uses true future inputs to test decoder compatibility; this is an oracle diagnostic, not a deployable forecast."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/redundant_sensor_control.yaml"))
    parser.add_argument("--output", type=Path, default=Path("runs/redundant_information_audit.json"))
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=4)
    args = parser.parse_args()
    if args.train_stride < 1 or args.val_stride < 1:
        raise ValueError("Strides must be positive")
    os.environ["FYP_DATA_CONFIG"] = str(args.data_config)
    os.environ["FYP_SENSOR_LOSS"] = "1"
    os.environ["FYP_CUE_MODE"] = "replace"
    os.environ["FYP_SHIFT_MODE"] = "inversion"
    injector = build_shortcut_injector()
    if not injector.mask_target_history or injector.cue_mode != "replace":
        raise ValueError("Expected replacement proxy and masked target history")
    kwargs = research_dataset_kwargs()
    train = ETTh1Dataset(flag="train", **kwargs)
    val = ETTh1Dataset(flag="val", **kwargs)
    start = len(val) // 2 + val.seq_len + val.pred_len
    train_loader = DataLoader(Subset(train, range(0, len(train), args.train_stride)), batch_size=64)
    val_loader = DataLoader(Subset(val, range(start, len(val), args.val_stride)), batch_size=64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = {"dataset_config": str(args.data_config), "train_windows": len(train_loader.dataset),
              "later_val_windows": len(val_loader.dataset), "target": kwargs["target"], "variants": {},
              "note": "Fixed-alpha linear probes predict mean future target, not the full horizon. They measure accessible information, not causal structure or deployable repair."}
    for name in ("current", "no_pica", "no_consistency"):
        record = torch.load(args.checkpoint_dir / f"{name}.pt", map_location=device, weights_only=True)
        if record["variant"] != name:
            raise ValueError(f"Checkpoint variant mismatch: {name}")
        train_features, train_y = encode_features(record, train_loader, injector, device)
        val_features, val_y = encode_features(record, val_loader, injector, device)
        routes = {route: ridge_score(train_features[route], train_y, val_features[route], val_y)
                  for route in train_features}
        routes["z_inv_plus_z_e"] = ridge_score(
            np.concatenate((train_features["z_inv"], train_features["z_e"]), axis=1), train_y,
            np.concatenate((val_features["z_inv"], val_features["z_e"]), axis=1), val_y)
        output["variants"][name] = {"projection": projection_audit(record, train, injector.target_idx),
                                    "oracle_decoder": oracle_decoder_audit(record, val_loader, injector.target_idx, device),
                                    "routes": routes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
