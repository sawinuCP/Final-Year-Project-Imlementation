"""Diagnostic: does Z_e contain useful information omitted from Z_inv?

Fits small, identical ridge probes on frozen Stage-1 states. This is an
architecture diagnostic, not a fair comparison of final forecasting models.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from _project_root import setup

setup()

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader, Subset

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE


def extract(dataset, viae, hypernet, injector, device, shifted=False, stride=16):
    loader = DataLoader(Subset(dataset, range(0, len(dataset), stride)), batch_size=32)
    inv_parts, env_parts, targets = [], [], []
    with torch.no_grad():
        modulation = hypernet(torch.tensor([[1.0]], device=device))
        for x, y, _ in loader:
            x = injector.inject_shortcut(x.to(device), is_ood=shifted)
            z_inv, _, _, z_e, _, _ = viae.encode(x, modulation, deterministic=True)
            inv_parts.append(torch.cat((z_inv.mean(dim=1), z_inv[:, -1]), dim=-1).cpu().numpy())
            env_parts.append(torch.cat((z_e.mean(dim=1), z_e[:, -1]), dim=-1).cpu().numpy())
            targets.append(y[:, :, -1].mean(dim=1).numpy())
    return np.concatenate(inv_parts), np.concatenate(env_parts), np.concatenate(targets)


def scores(pred, truth):
    return {"mse": float(np.mean((pred - truth) ** 2)),
            "mae": float(np.mean(np.abs(pred - truth)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(os.environ.get("FYP_CHECKPOINT_DIR", "checkpoints")))
    parser.add_argument("--output", type=Path, default=Path("runs/latent_route_probe.json"))
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--include-test", action="store_true",
                        help="Descriptive final check only, after route selection is frozen")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint_dir / "stage1_viae.pt", map_location=device)
    if checkpoint.get("format_version") != 2:
        raise RuntimeError("Route probe needs a v2 Stage-1 checkpoint")
    viae = ActiveVIAE(d_inv=16, d_e=4).to(device)
    viae.load_state_dict(checkpoint["viae_state_dict"])
    viae.eval()
    hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device)
    hypernet.load_state_dict(checkpoint["hypernet_state_dict"])
    hypernet.eval()
    injector = build_shortcut_injector()

    datasets = {flag: ETTh1Dataset(flag=flag) for flag in ("train", "val")}
    train_inv, train_env, train_y = extract(datasets["train"], viae, hypernet, injector, device, stride=args.stride)
    val_inv, val_env, val_y = extract(datasets["val"], viae, hypernet, injector, device, stride=args.stride)
    val_ood_inv, val_ood_env, _ = extract(datasets["val"], viae, hypernet, injector, device, shifted=True, stride=args.stride)
    if args.include_test:
        test_dataset = ETTh1Dataset(flag="test")
        test_id_inv, test_id_env, test_y = extract(test_dataset, viae, hypernet, injector, device, stride=args.stride)
        test_ood_inv, test_ood_env, _ = extract(test_dataset, viae, hypernet, injector, device, shifted=True, stride=args.stride)

    routes = {
        "z_inv_only": (train_inv, val_inv, val_ood_inv),
        "z_e_only": (train_env, val_env, val_ood_env),
        "z_inv_plus_z_e": (
            np.concatenate((train_inv, train_env), axis=1),
            np.concatenate((val_inv, val_env), axis=1),
            np.concatenate((val_ood_inv, val_ood_env), axis=1),
        ),
    }
    results = {"probe_target": "mean standardized future OT over 96 hours",
               "sample_stride": args.stride, "sample_counts": {"train": len(train_y), "val": len(val_y)},
               "note": "Frozen Stage-1 ridge probes; diagnostic only, not final forecasting comparison."}
    for name, (train_x, val_x, val_ood_x) in routes.items():
        candidates = [(alpha, Ridge(alpha=alpha).fit(train_x, train_y)) for alpha in (0.1, 1.0, 10.0, 100.0)]
        alpha, model = min(candidates, key=lambda item: scores(item[1].predict(val_x), val_y)["mse"])
        result = {"chosen_alpha_on_val": alpha,
                  "validation_id": scores(model.predict(val_x), val_y),
                  "validation_shifted": scores(model.predict(val_ood_x), val_y)}
        if name == "z_inv_plus_z_e":
            neutral = val_ood_x.copy()
            neutral[:, train_inv.shape[1]:] = train_env.mean(axis=0)
            result["validation_shifted_with_z_e_neutralized"] = scores(model.predict(neutral), val_y)
        if args.include_test:
            if name == "z_inv_only":
                id_x, ood_x = test_id_inv, test_ood_inv
            elif name == "z_e_only":
                id_x, ood_x = test_id_env, test_ood_env
            else:
                id_x = np.concatenate((test_id_inv, test_id_env), axis=1)
                ood_x = np.concatenate((test_ood_inv, test_ood_env), axis=1)
            result["test_id"] = scores(model.predict(id_x), test_y)
            result["test_shifted"] = scores(model.predict(ood_x), test_y)
        results[name] = result

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
