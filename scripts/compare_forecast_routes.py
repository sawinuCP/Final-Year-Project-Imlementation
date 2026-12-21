"""Train and compare Z_inv-only versus [Z_inv, Z_e] forecasting routes.

Both routes use the same channel-independent PatchTST parameters and training
schedule. The combined route processes more latent channels and also uses the
pretrained environmental decoder. This is a validation experiment, not proof
that either representation is causal.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from _project_root import setup, limit_batches, batch_count

setup()

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage2_forecaster.patchtst_module import LatentPatchTST


def encoded(viae, modulation, x, route):
    z_inv, _, _, z_e, _, _ = viae.encode(x, modulation, deterministic=True)
    return z_inv if route == "inv" else torch.cat((z_inv, z_e), dim=-1)


def observed_forecast(viae, z_pred, route, d_inv, neutralize_ze=False):
    if route == "inv":
        return viae.decode(z_pred, None)
    z_inv, z_e = z_pred[..., :d_inv], z_pred[..., d_inv:]
    if neutralize_ze:
        z_e = torch.zeros_like(z_e)
    return viae.decode(z_inv, z_e)


def evaluate(model, viae, modulation, loader, injector, device, route, shifted=False, neutralize_ze=False):
    model.eval()
    total_sq, ot_sq, count, ot_count = 0.0, 0.0, 0, 0
    with torch.no_grad():
        for x, y, _ in limit_batches(loader):
            x, y = x.to(device), y.to(device)
            x = injector.inject_shortcut(x, is_ood=shifted)
            z_x = encoded(viae, modulation, x, route)
            z_pred = model(z_x)
            forecast = observed_forecast(viae, z_pred, route, viae.d_inv, neutralize_ze)
            error = forecast - y
            total_sq += error.square().sum().item()
            ot_sq += error[..., -1].square().sum().item()
            count += error.numel()
            ot_count += error[..., -1].numel()
    return {"all_channel_mse": total_sq / count, "ot_mse": ot_sq / ot_count,
            "windows": len(loader.dataset) if os.environ.get("FYP_MAX_BATCHES") is None else
                       min(len(loader.dataset), int(os.environ["FYP_MAX_BATCHES"]) * loader.batch_size)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(os.environ.get("FYP_CHECKPOINT_DIR", "checkpoints")))
    parser.add_argument("--output", type=Path, default=Path("runs/forecast_route_comparison.json"))
    args = parser.parse_args()
    seed = int(os.environ.get("FYP_SEED", "42"))
    epochs = int(os.environ.get("FYP_STAGE2_EPOCHS", "15"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint_dir / "stage1_viae.pt", map_location=device)
    if checkpoint.get("format_version") != 2:
        raise RuntimeError("Train a v2 Stage-1 checkpoint first")

    viae = ActiveVIAE(d_inv=16, d_e=4).to(device)
    viae.load_state_dict(checkpoint["viae_state_dict"])
    viae.eval()
    hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device)
    hypernet.load_state_dict(checkpoint["hypernet_state_dict"])
    hypernet.eval()
    with torch.no_grad():
        modulation = hypernet(torch.tensor([[1.0]], device=device))
    injector = build_shortcut_injector()

    train_dataset = ETTh1Dataset(flag="train")
    val_dataset = ETTh1Dataset(flag="val")
    split = len(val_dataset) // 2
    later_start = split + val_dataset.seq_len + val_dataset.pred_len
    selection_loader = DataLoader(Subset(val_dataset, range(split)), batch_size=32)
    comparison_loader = DataLoader(Subset(val_dataset, range(later_start, len(val_dataset))), batch_size=32)
    results = {"selection": "first validation segment, ID OT MSE",
               "comparison": "later validation segment after a lookback+horizon gap",
               "epochs_budget": epochs,
               "quick_smoke_only": bool(os.environ.get("FYP_MAX_BATCHES")),
               "routes": {}}

    for route, channels in (("inv", viae.d_inv), ("both", viae.d_inv + viae.d_e)):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, drop_last=True,
                                  generator=torch.Generator().manual_seed(seed))
        model = LatentPatchTST(seq_len=96, pred_len=96, d_inv=channels,
                               patch_len=16, stride=8, d_model=64, dropout=0.15).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
        best_score = float("inf")
        best_epoch = None
        best_state = None
        for epoch in range(1, epochs + 1):
            model.train()
            latent_loss_sum = 0.0
            for x, y, _ in limit_batches(train_loader):
                x, y = x.to(device), y.to(device)
                x = injector.inject_shortcut(x, is_ood=False)
                with torch.no_grad():
                    z_x = encoded(viae, modulation, x, route)
                    z_y = encoded(viae, modulation, y, route)
                loss = nn.functional.mse_loss(model(z_x), z_y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                latent_loss_sum += loss.item()
            selection = evaluate(model, viae, modulation, selection_loader, injector, device, route)
            print(f"{route} epoch {epoch}/{epochs}: latent MSE {latent_loss_sum / batch_count(train_loader):.4f}; "
                  f"selection OT MSE {selection['ot_mse']:.4f}", flush=True)
            if selection["ot_mse"] < best_score:
                best_score = selection["ot_mse"]
                best_epoch = epoch
                best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict(best_state)
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"route": route, "state_dict": best_state, "best_epoch": best_epoch,
                    "format_version": 1}, args.checkpoint_dir / f"route_{route}.pt")
        result = {"forecaster_parameter_count": sum(p.numel() for p in model.parameters()),
                  "best_epoch": best_epoch, "selection_id_ot_mse": best_score,
                  "comparison_id": evaluate(model, viae, modulation, comparison_loader, injector, device, route),
                  "comparison_shifted": evaluate(model, viae, modulation, comparison_loader, injector, device, route, shifted=True)}
        if route == "both":
            result["comparison_shifted_ze_zeroed"] = evaluate(
                model, viae, modulation, comparison_loader, injector, device,
                route, shifted=True, neutralize_ze=True
            )
        results["routes"][route] = result

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
