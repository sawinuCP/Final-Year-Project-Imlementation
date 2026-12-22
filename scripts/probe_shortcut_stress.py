"""Preflight a controlled sensor-loss shortcut with a channel-mixing ERM model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from _project_root import setup, limit_batches

setup()

import torch
from torch.utils.data import DataLoader, Subset

from src.baselines.cross_channel_mlp import CrossChannelMLP
from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector


def masked_observation(x, injector, shifted=False, cue=True):
    observed = injector.inject_shortcut(x, is_ood=shifted) if cue else x.clone()
    observed[..., -1] = 0.0  # OT history unavailable to the forecaster.
    return observed


def evaluate(model, loader, injector, device, shifted=False, cue=True):
    total, count = 0.0, 0
    model.eval()
    with torch.no_grad():
        for x, y, _ in limit_batches(loader):
            x, y = x.to(device), y.to(device)
            prediction = model(masked_observation(x, injector, shifted, cue))
            error = prediction[..., -1] - y[..., -1]
            total += error.square().sum().item()
            count += error.numel()
    return total / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/shortcut_stress_preflight.json"))
    args = parser.parse_args()
    seed = int(os.environ.get("FYP_SEED", "42"))
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    injector = build_shortcut_injector()
    train_loader = DataLoader(ETTh1Dataset(flag="train"), batch_size=32, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    validation = ETTh1Dataset(flag="val")
    start = len(validation) // 2 + validation.seq_len + validation.pred_len
    validation_loader = DataLoader(Subset(validation, range(start, len(validation))), batch_size=32)
    model = CrossChannelMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    epochs = int(os.environ.get("FYP_STRESS_EPOCHS", "5"))
    for epoch in range(epochs):
        model.train()
        for x, y, _ in limit_batches(train_loader):
            x, y = x.to(device), y.to(device)
            prediction = model(masked_observation(x, injector))
            loss = (prediction[..., -1] - y[..., -1]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Stress preflight epoch {epoch + 1}/{epochs}: OT loss {loss.item():.4f}", flush=True)
    id_mse = evaluate(model, validation_loader, injector, device)
    shifted_mse = evaluate(model, validation_loader, injector, device, shifted=True)
    no_cue_mse = evaluate(model, validation_loader, injector, device, cue=False)
    result = {
        "protocol": "OT history hidden after separate-channel observed-history cue is constructed; future labels never enter the cue",
        "quick_smoke_only": bool(os.environ.get("FYP_MAX_BATCHES")),
        "id_ot_mse": id_mse,
        "shifted_ot_mse": shifted_mse,
        "no_cue_ot_mse": no_cue_mse,
        "shifted_ot_mse_increase_percent": 100 * (shifted_mse / id_mse - 1),
        "note": "Controlled sensor-loss preflight only. It does not evaluate the current proposed model or establish natural OOD robustness.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
