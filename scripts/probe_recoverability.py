"""Can non-proxy observed sensors forecast OT when OT history is unavailable?

Equal-capacity supervised controls use fixed input masks and the same training
windows, target, seed, optimizer, and epoch budget. Validation is exploratory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from _project_root import setup, limit_batches, research_dataset_kwargs
except ModuleNotFoundError:
    from scripts._project_root import setup, limit_batches, research_dataset_kwargs

setup()

import torch
import numpy as np
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader, Subset

from src.baselines.cross_channel_mlp import CrossChannelMLP
from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector


def masked_view(x, injector, route, shifted=False):
    """Build the proxy before masking OT; never read the future label."""
    if route not in ("proxy_only", "other_sensors", "proxy_and_other"):
        raise ValueError(f"Unknown input route: {route}")
    view = injector.inject_shortcut(x, is_ood=shifted)
    view[..., injector.target_idx] = 0.0
    if route == "proxy_only":
        keep = view[..., injector.channel_idx].clone()
        view.zero_()
        view[..., injector.channel_idx] = keep
    elif route == "other_sensors":
        view[..., injector.channel_idx] = 0.0
    return view


def evaluate(model, loader, injector, device, route, shifted=False):
    model.eval()
    squared_sum, absolute_sum, count = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y, _ in limit_batches(loader):
            view = masked_view(x.to(device), injector, route, shifted)
            error = model(view)[..., -1] - y.to(device)[..., -1]
            squared_sum += error.square().sum().item()
            absolute_sum += error.abs().sum().item()
            count += error.numel()
    return {"ot_mse": squared_sum / count, "ot_mae": absolute_sum / count,
            "windows": count // loader.dataset.dataset.pred_len}


def linear_features(loader, injector):
    features, targets = [], []
    for x, y, _ in limit_batches(loader):
        view = masked_view(x, injector, "other_sensors")
        features.append(view[:, -24:, :].reshape(x.shape[0], -1).numpy())
        targets.append(y[..., -1].numpy())
    return np.concatenate(features), np.concatenate(targets)


def linear_recoverability(train_dataset, val_dataset, injector):
    """Tune ridge strength on early validation; score only later validation."""
    split = len(val_dataset) // 2
    later_start = split + val_dataset.seq_len + val_dataset.pred_len
    train = DataLoader(train_dataset, batch_size=128, shuffle=False)
    early = DataLoader(Subset(val_dataset, range(split)), batch_size=128)
    later = DataLoader(Subset(val_dataset, range(later_start, len(val_dataset))), batch_size=128)
    train_x, train_y = linear_features(train, injector)
    early_x, early_y = linear_features(early, injector)
    later_x, later_y = linear_features(later, injector)
    candidates = [(alpha, Ridge(alpha=alpha).fit(train_x, train_y))
                  for alpha in (1.0, 10.0, 100.0, 1000.0)]
    alpha, model = min(candidates, key=lambda pair:
                       float(np.mean((pair[1].predict(early_x) - early_y) ** 2)))
    prediction = model.predict(later_x)
    return {"selected_alpha_on_early_validation": alpha,
            "later_validation_ot_mse": float(np.mean((prediction - later_y) ** 2)),
            "later_validation_ot_mae": float(np.mean(np.abs(prediction - later_y))),
            "windows": len(later_y), "input": "last 24 hours of other sensors; proxy and OT masked"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/recoverability_probe.json"))
    args = parser.parse_args()
    seed = int(os.environ.get("FYP_SEED", "42"))
    epochs = int(os.environ.get("FYP_RECOVERABILITY_EPOCHS", "5"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    injector = build_shortcut_injector()
    if injector.cue_mode != "replace" or not injector.mask_target_history:
        raise ValueError("Recoverability probe requires replacement cue and masked OT history")
    dataset_kwargs = research_dataset_kwargs()
    train_dataset = ETTh1Dataset(flag="train", **dataset_kwargs)
    val_dataset = ETTh1Dataset(flag="val", **dataset_kwargs)
    start = len(val_dataset) // 2 + val_dataset.seq_len + val_dataset.pred_len
    eval_loader = DataLoader(Subset(val_dataset, range(start, len(val_dataset))), batch_size=32)
    models = {}
    parameter_count = None
    for route in ("proxy_only", "other_sensors", "proxy_and_other"):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = CrossChannelMLP().to(device)
        parameter_count = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True,
                                  generator=torch.Generator().manual_seed(seed))
        for epoch in range(epochs):
            model.train()
            for x, y, _ in limit_batches(train_loader):
                view = masked_view(x.to(device), injector, route)
                error = model(view)[..., -1] - y.to(device)[..., -1]
                loss = error.square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            print(f"{route}: epoch {epoch + 1}/{epochs} OT loss {loss.item():.4f}", flush=True)
        models[route] = {
            "id": evaluate(model, eval_loader, injector, device, route),
            "shifted": evaluate(model, eval_loader, injector, device, route, shifted=True),
        }
    constant_sq, constant_abs, count = 0.0, 0.0, 0
    for _, y, _ in limit_batches(eval_loader):
        ot = y[..., -1]
        constant_sq += ot.square().sum().item()
        constant_abs += ot.abs().sum().item()
        count += ot.numel()
    output = {
        "split": "later_validation",
        "quick_smoke_only": bool(os.environ.get("FYP_MAX_BATCHES")),
        "seed": seed,
        "epochs": epochs,
        "parameters_per_model": parameter_count,
        "constant_zero": {"ot_mse": constant_sq / count, "ot_mae": constant_abs / count},
        "models": models,
        "other_sensor_ridge": None if os.environ.get("FYP_MAX_BATCHES") else
                              linear_recoverability(train_dataset, val_dataset, injector),
        "note": "All routes train on ID only. OT history is hidden after proxy construction. The other-sensors route masks the proxy as well. Low other-sensor error suggests recoverable signal, but does not demonstrate repair or causal invariance. The 48-step circular shift was selected during development.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
