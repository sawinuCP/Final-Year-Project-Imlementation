"""Matched-budget training ablations for the latent representation.

All variants retain the same trainable architecture and forecasting route.
Only PICA input/target projection or consistency-loss weight changes.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from _project_root import setup, limit_batches, batch_count, research_dataset_kwargs
except ModuleNotFoundError:
    from scripts._project_root import setup, limit_batches, batch_count, research_dataset_kwargs

setup()

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.stage1_state_constructor.crib_loss import CRIBLoss
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage2_forecaster.patchtst_module import LatentPatchTST


VARIANTS = {
    "current": {"projection_mode": "pica", "consistency_weight": 0.5},
    "no_pica": {"projection_mode": "identity", "consistency_weight": 0.5},
    "no_consistency": {"projection_mode": "pica", "consistency_weight": 0.0},
}
SHIFT_CASES = ("circular_shift", "inversion", "lagged_inversion")


def seeded_loader(dataset, seed):
    return DataLoader(dataset, batch_size=32, shuffle=True, drop_last=True,
                      generator=torch.Generator().manual_seed(seed))


def fit_representation(train_dataset, injector, variant, seed, epochs, device):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    viae = ActiveVIAE(projection_mode=variant["projection_mode"]).to(device)
    # PICA is fitted on the same unmodified training split in every variant.
    # The no-PICA branch keeps the buffers but bypasses the projection.
    raw = train_dataset.data_x
    split = len(raw) // 2
    viae.pica.fit(torch.as_tensor(raw[:split], dtype=torch.float32),
                  torch.as_tensor(raw[split:], dtype=torch.float32))
    hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device)
    crib = CRIBLoss(d_inv=16, gamma_consistency=variant["consistency_weight"], lambda_res=0.2).to(device)
    optimizer = torch.optim.Adam(list(viae.parameters()) + list(hypernet.parameters()) +
                                 list(crib.parameters()), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    loader = seeded_loader(train_dataset, seed)
    final_loss = None
    for epoch in range(epochs):
        viae.train()
        hypernet.train()
        loss_sum = 0.0
        for x, _, domain in limit_batches(loader):
            x, domain = x.to(device), domain.to(device)
            observed = injector.inject_shortcut(x)
            target = (viae.pica.project_invariant(x) if variant["projection_mode"] == "pica" else x)
            beta = torch.exp(torch.empty(1, 1, device=device).uniform_(-2.0, 2.0))
            modulation = hypernet(beta)
            clean = viae(observed, modulation)
            noisy = viae(observed + torch.randn_like(observed) * 0.05, modulation)
            loss = crib(clean, noisy, observed, target, beta=float(beta.item()), domain_labels=domain)["loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        final_loss = loss_sum / batch_count(loader)
        scheduler.step(final_loss)
        print(f"Stage 1 {variant['projection_mode']}/consistency={variant['consistency_weight']} "
              f"epoch {epoch + 1}/{epochs}: loss {final_loss:.4f}", flush=True)
    viae.eval()
    hypernet.eval()
    return viae, hypernet, final_loss


def fit_forecaster(train_dataset, injector, viae, hypernet, seed, epochs, device):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    forecaster = LatentPatchTST(seq_len=96, pred_len=96, d_inv=16,
                                patch_len=16, stride=8, d_model=64, dropout=0.15).to(device)
    optimizer = torch.optim.Adam(forecaster.parameters(), lr=5e-4, weight_decay=1e-5)
    loader = seeded_loader(train_dataset, seed)
    with torch.no_grad():
        modulation = hypernet(torch.tensor([[1.0]], device=device))
    final_loss = None
    for epoch in range(epochs):
        forecaster.train()
        loss_sum = 0.0
        for x, y, _ in limit_batches(loader):
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                z_x = viae.encode(injector.inject_shortcut(x), modulation, deterministic=True)[0]
                z_y = viae.encode(y, modulation, deterministic=True)[0]
            loss = nn.functional.mse_loss(forecaster(z_x), z_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        final_loss = loss_sum / batch_count(loader)
        print(f"Stage 2 epoch {epoch + 1}/{epochs}: loss {final_loss:.4f}", flush=True)
    forecaster.eval()
    return forecaster, final_loss


def evaluate(viae, hypernet, forecaster, loader, injector, device, case):
    previous_mode = injector.shift_mode
    if case in SHIFT_CASES:
        injector.shift_mode = case
    squared, absolute, count = 0.0, 0.0, 0
    all_squared, all_absolute, all_count = 0.0, 0.0, 0
    with torch.no_grad():
        modulation = hypernet(torch.tensor([[1.0]], device=device))
        for x, y, _ in limit_batches(loader):
            x, y = x.to(device), y.to(device)
            observed = injector.inject_shortcut(x, is_ood=case in SHIFT_CASES)
            if case == "no_cue":
                observed[..., injector.channel_idx] = 0.0
            z = viae.encode(observed, modulation, deterministic=True)[0]
            prediction = viae.decode(forecaster(z), None)
            error = prediction - y
            ot_error = error[..., -1]
            squared += ot_error.square().sum().item()
            absolute += ot_error.abs().sum().item()
            count += ot_error.numel()
            all_squared += error.square().sum().item()
            all_absolute += error.abs().sum().item()
            all_count += error.numel()
    injector.shift_mode = previous_mode
    return {"ot_mse": squared / count, "ot_mae": absolute / count,
            "all_channel_mse": all_squared / all_count, "all_channel_mae": all_absolute / all_count,
            "windows": count // loader.dataset.dataset.pred_len}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/representation_ablations.json"))
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    args = parser.parse_args()
    seed = int(os.environ.get("FYP_SEED", "42"))
    stage1_epochs = int(os.environ.get("FYP_STAGE1_EPOCHS", "20"))
    stage2_epochs = int(os.environ.get("FYP_STAGE2_EPOCHS", "15"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    injector = build_shortcut_injector()
    if injector.cue_mode != "replace" or not injector.mask_target_history:
        raise ValueError("This comparison requires replacement cue and masked OT history")
    dataset_kwargs = research_dataset_kwargs()
    train_dataset = ETTh1Dataset(flag="train", **dataset_kwargs)
    val_dataset = ETTh1Dataset(flag="val", **dataset_kwargs)
    start = len(val_dataset) // 2 + val_dataset.seq_len + val_dataset.pred_len
    validation = DataLoader(Subset(val_dataset, range(start, len(val_dataset))), batch_size=32)
    results = {}
    for name, variant in VARIANTS.items():
        viae, hypernet, s1_loss = fit_representation(train_dataset, injector, variant, seed, stage1_epochs, device)
        forecaster, s2_loss = fit_forecaster(train_dataset, injector, viae, hypernet, seed, stage2_epochs, device)
        scores = {case: evaluate(viae, hypernet, forecaster, validation, injector, device, case)
                  for case in ("id",) + SHIFT_CASES + ("no_cue",)}
        results[name] = {
            "projection_mode": variant["projection_mode"],
            "consistency_weight": variant["consistency_weight"],
            "stage1_parameters": sum(p.numel() for p in viae.parameters()) + sum(p.numel() for p in hypernet.parameters()),
            "stage2_parameters": sum(p.numel() for p in forecaster.parameters()),
            "final_stage1_loss": s1_loss,
            "final_stage2_latent_loss": s2_loss,
            "evaluation": scores,
        }
        if args.checkpoint_dir is not None:
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"variant": name, "projection_mode": variant["projection_mode"],
                        "viae": viae.state_dict(), "hypernet": hypernet.state_dict(),
                        "forecaster": forecaster.state_dict()}, args.checkpoint_dir / f"{name}.pt")
    output = {
        "seed": seed,
        "stage1_epochs": stage1_epochs,
        "stage2_epochs": stage2_epochs,
        "quick_smoke_only": bool(os.environ.get("FYP_MAX_BATCHES")),
        "train_view": "ID replacement proxy, OT history masked",
        "selection": "No variant selected or tuned on validation; fixed training schedule",
        "evaluation_split": "later validation after lookback+horizon gap",
        "results": results,
        "note": "The 48-step circular shift was chosen during development. Alternative inversion shifts are transfer screens, not independent real-world OOD tests. This compares representations without a live detector or repair; it cannot establish causal disentanglement.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
