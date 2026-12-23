"""Fixed-budget full-horizon routes from a saved no-PICA representation.

Exploratory validation only. This deliberately tests simple alternatives before
adding a live detector or claiming causal repair. It never reads the test split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

try:
    from _project_root import limit_batches, research_dataset_kwargs, setup
except ModuleNotFoundError:
    from scripts._project_root import limit_batches, research_dataset_kwargs, setup

setup()

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.baselines.cross_channel_mlp import CrossChannelMLP
from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage2_forecaster.patchtst_module import LatentPatchTST


CASES = ("id", "inversion", "no_cue")
ROUTES = ("saved_inv", "combined", "combined_dropout", "raw_proxy", "raw_proxy_dropout", "raw_sensors")


def observed(x: torch.Tensor, injector, case: str) -> torch.Tensor:
    view = injector.inject_shortcut(x, is_ood=(case == "inversion"))
    if case == "no_cue":
        view[..., injector.channel_idx] = 0.0
    return view


def train_view(x: torch.Tensor, injector, dropout: bool, probability: float) -> torch.Tensor:
    view = observed(x, injector, "id")
    if dropout:
        mask = torch.rand(view.shape[0], device=view.device) < probability
        view[mask, :, injector.channel_idx] = 0.0
    return view


def latent_pair(viae, modulation, view, y, combined: bool):
    z_inv, _, _, z_e, _, _ = viae.encode(view, modulation, deterministic=True)
    future_inv, _, _, future_e, _, _ = viae.encode(y, modulation, deterministic=True)
    if combined:
        return torch.cat((z_inv, z_e), dim=-1), torch.cat((future_inv, future_e), dim=-1)
    return z_inv, future_inv


def predict(model, route: str, view, viae, modulation):
    if route.startswith("raw_"):
        return model(view)
    z_inv, _, _, z_e, _, _ = viae.encode(view, modulation, deterministic=True)
    if route == "saved_inv":
        return viae.decode(model(z_inv), None)
    pred = model(torch.cat((z_inv, z_e), dim=-1))
    return viae.decode(pred[..., :viae.d_inv], pred[..., viae.d_inv:])


def evaluate(model, route, loader, injector, viae, modulation, device, case):
    model.eval()
    sums = {"ot_squared": 0.0, "ot_absolute": 0.0, "all_squared": 0.0, "all_absolute": 0.0,
            "ot_count": 0, "all_count": 0}
    with torch.no_grad():
        for x, y, _ in limit_batches(loader):
            x, y = x.to(device), y.to(device)
            view = observed(x, injector, case)
            if route == "raw_sensors":
                view[..., injector.channel_idx] = 0.0
            forecast = predict(model, route, view, viae, modulation)
            error = forecast - y
            ot_error = error[..., injector.target_idx]
            sums["ot_squared"] += ot_error.square().sum().item()
            sums["ot_absolute"] += ot_error.abs().sum().item()
            sums["all_squared"] += error.square().sum().item()
            sums["all_absolute"] += error.abs().sum().item()
            sums["ot_count"] += ot_error.numel()
            sums["all_count"] += error.numel()
    return {"ot_mse": sums["ot_squared"] / sums["ot_count"],
            "ot_mae": sums["ot_absolute"] / sums["ot_count"],
            "all_channel_mse": None if route.startswith("raw_") else sums["all_squared"] / sums["all_count"],
            "all_channel_mae": None if route.startswith("raw_") else sums["all_absolute"] / sums["all_count"],
            "windows": sums["ot_count"] // loader.dataset.dataset.pred_len}


def fit(route, train, injector, viae, modulation, seed, epochs, dropout_probability, device):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    raw = route.startswith("raw_")
    combined = route.startswith("combined")
    dropout = route.endswith("dropout")
    model = (CrossChannelMLP() if raw else LatentPatchTST(
        seq_len=96, pred_len=96, d_inv=20, patch_len=16, stride=8, d_model=64, dropout=0.15)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3 if raw else 5e-4, weight_decay=1e-5)
    loader = DataLoader(train, batch_size=32, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed))
    for epoch in range(epochs):
        model.train()
        total, batches = 0.0, 0
        for x, y, _ in limit_batches(loader):
            x, y = x.to(device), y.to(device)
            view = train_view(x, injector, dropout, dropout_probability)
            if route == "raw_sensors":
                view[..., injector.channel_idx] = 0.0
            if raw:
                loss = nn.functional.mse_loss(model(view)[..., injector.target_idx], y[..., injector.target_idx])
            else:
                with torch.no_grad():
                    z_x, z_y = latent_pair(viae, modulation, view, y, combined)
                loss = nn.functional.mse_loss(model(z_x), z_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            batches += 1
        print(f"{route} epoch {epoch + 1}/{epochs}: train loss {total / batches:.5f}", flush=True)
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--representation-checkpoint", type=Path, required=True,
                        help="Saved no_pica.pt from the earlier matched representation run")
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/redundant_sensor_control.yaml"))
    parser.add_argument("--output", type=Path, default=Path("runs/signal_preserving_routes.json"))
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--dropout-probability", type=float, default=0.5)
    parser.add_argument("--saved-only", action="store_true", help="Replay the saved no-PICA forecaster without new training")
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.dropout_probability <= 1:
        raise ValueError("epochs must be positive and dropout probability within [0, 1]")
    os.environ["FYP_DATA_CONFIG"] = str(args.data_config)
    os.environ["FYP_SENSOR_LOSS"] = "1"
    os.environ["FYP_CUE_MODE"] = "replace"
    os.environ["FYP_SHIFT_MODE"] = "inversion"
    injector = build_shortcut_injector()
    if not injector.mask_target_history or injector.cue_mode != "replace":
        raise ValueError("Expected replacement proxy and hidden OT history")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    record = torch.load(args.representation_checkpoint, map_location=device, weights_only=True)
    if record.get("variant") != "no_pica" or record.get("projection_mode") != "identity":
        raise ValueError("Pass a saved no_pica representation checkpoint")
    viae = ActiveVIAE(projection_mode="identity").to(device).eval()
    viae.load_state_dict(record["viae"])
    hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device).eval()
    hypernet.load_state_dict(record["hypernet"])
    saved_inv = LatentPatchTST(seq_len=96, pred_len=96, d_inv=16, patch_len=16,
                                stride=8, d_model=64, dropout=0.15).to(device).eval()
    saved_inv.load_state_dict(record["forecaster"])
    with torch.no_grad():
        modulation = hypernet(torch.tensor([[1.0]], device=device))
    kwargs = research_dataset_kwargs()
    train = ETTh1Dataset(flag="train", **kwargs)
    val = ETTh1Dataset(flag="val", **kwargs)
    start = len(val) // 2 + val.seq_len + val.pred_len
    later = DataLoader(Subset(val, range(start, len(val))), batch_size=32)
    results = {"seed": args.seed, "epochs": args.epochs,
               "quick_smoke_only": bool(os.environ.get("FYP_MAX_BATCHES")),
               "dropout_probability": args.dropout_probability,
               "representation_checkpoint": str(args.representation_checkpoint),
               "representation_checkpoint_sha256": hashlib.sha256(args.representation_checkpoint.read_bytes()).hexdigest(),
               "data_sha256": hashlib.sha256(Path(kwargs["root_path"]).read_bytes()).hexdigest(),
               "split": "later validation after lookback+horizon gap",
               "selection": "fixed routes and epochs; no checkpoint or hyperparameter selected on later validation",
               "routes": {},
               "note": "The saved no-PICA Stage 1 is fixed. Combined latent and raw controls train for the same new Stage 2 epoch budget; raw and latent architectures have different parameter counts. Dropout masks the entire proxy for each training window with fixed probability. No live monitoring or repair is evaluated."}
    for route in ROUTES[:1] if args.saved_only else ROUTES:
        model = (saved_inv if route == "saved_inv" else
                 fit(route, train, injector, viae, modulation, args.seed, args.epochs,
                     args.dropout_probability, device))
        scores = {case: evaluate(model, route, later, injector, viae, modulation, device, case)
                  for case in CASES}
        results["routes"][route] = {"parameters": sum(p.numel() for p in model.parameters()),
                                    "scores": scores}
        if args.checkpoint_dir is not None and route != "saved_inv":
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"route": route, "seed": args.seed, "model": model.state_dict(),
                        "representation_checkpoint": str(args.representation_checkpoint)},
                       args.checkpoint_dir / f"{route}.pt")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
