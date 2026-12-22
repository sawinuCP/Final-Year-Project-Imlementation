"""Train local comparison baselines on ETTh1 (ERM, frozen AE, IRM-PatchTST)."""

from _project_root import setup, limit_batches, batch_count

setup()

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.baselines.erm_patchtst import ERMPatchTST
from src.baselines.irm_patchtst import IRMPatchTST
from src.baselines.latent_tsf import LatentTSFModel
from src.baselines.cross_channel_mlp import CrossChannelMLP
from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector


def train_baselines():
    print("=" * 80)
    print("TRAINING LITERATURE COMPETITOR BASELINES ON ETTh1 (FP32 Precision)")
    print("=" * 80)

    checkpoint_dir = Path(os.environ.get("FYP_CHECKPOINT_DIR", "checkpoints")) / "baselines"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(os.environ.get("FYP_SEED", "42")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target Hardware: {device} | Precision: torch.float32\n")

    train_dataset = ETTh1Dataset(
        root_path="data/raw/ETTh1.csv", flag="train", size=(96, 96), features="M"
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, drop_last=True)
    injector = build_shortcut_injector()

    in_features = 7
    seq_len = 96
    pred_len = 96

    print("--- [1/3] Training Standard ERM PatchTST ---")
    erm_model = ERMPatchTST(in_features=in_features, seq_len=seq_len, pred_len=pred_len).to(device)
    optimizer_erm = optim.Adam(erm_model.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.MSELoss()

    erm_epochs = int(os.environ.get("FYP_BASELINE_EPOCHS", "5"))
    for epoch in range(1, erm_epochs + 1):
        erm_model.train()
        total_loss = 0.0
        for bx, by, _ in limit_batches(train_loader):
            bx, by = bx.to(device), by.to(device)
            bx_poisoned = injector.inject_shortcut(bx, is_ood=False)

            pred = erm_model(bx_poisoned)
            loss = criterion(pred, by)

            optimizer_erm.zero_grad()
            loss.backward()
            optimizer_erm.step()
            total_loss += loss.item()
        print(f"  Epoch [{epoch:02d}/{erm_epochs:02d}] - ERM MSE Loss: {total_loss / batch_count(train_loader):.4f}")

    torch.save(erm_model.state_dict(), checkpoint_dir / "erm_patchtst.pt")
    print(f"  Saved ERM checkpoint to {checkpoint_dir / 'erm_patchtst.pt'}\n")

    print("--- Training channel-mixing ERM control ---")
    mixing_model = CrossChannelMLP(seq_len=seq_len, pred_len=pred_len, channels=in_features).to(device)
    mixing_optimizer = optim.Adam(mixing_model.parameters(), lr=1e-3, weight_decay=1e-5)
    for epoch in range(1, erm_epochs + 1):
        mixing_model.train()
        total_loss = 0.0
        for bx, by, _ in limit_batches(train_loader):
            bx, by = bx.to(device), by.to(device)
            pred = mixing_model(injector.inject_shortcut(bx))
            loss = criterion(pred, by)
            mixing_optimizer.zero_grad()
            loss.backward()
            mixing_optimizer.step()
            total_loss += loss.item()
        print(f"  Epoch [{epoch:02d}/{erm_epochs:02d}] - Mixing ERM MSE: {total_loss / batch_count(train_loader):.4f}")
    torch.save(mixing_model.state_dict(), checkpoint_dir / "cross_channel_mlp.pt")

    print("--- [2/3] Training local frozen-AE baseline (LatentTSF-inspired) ---")
    latent_tsf = LatentTSFModel(
        in_features=in_features, seq_len=seq_len, pred_len=pred_len, d_latent=8
    ).to(device)
    optimizer_ae = optim.Adam(latent_tsf.autoencoder.parameters(), lr=1e-3)

    ae_epochs = int(os.environ.get("FYP_BASELINE_AE_EPOCHS", "4"))
    print("  Step A: Pre-training LatentTSF Autoencoder on raw sequences...")
    for epoch in range(1, ae_epochs + 1):
        latent_tsf.autoencoder.train()
        ae_loss = 0.0
        for bx, _, _ in limit_batches(train_loader):
            bx = bx.to(device)
            recon = latent_tsf.autoencoder(bx)
            loss = criterion(recon, bx)

            optimizer_ae.zero_grad()
            loss.backward()
            optimizer_ae.step()
            ae_loss += loss.item()
        print(f"    AE Epoch [{epoch:02d}/{ae_epochs:02d}] - Reconstruction MSE: {ae_loss / batch_count(train_loader):.4f}")

    print("  Step B: Freezing Autoencoder weights (requires_grad = False)...")
    latent_tsf.freeze_autoencoder()

    optimizer_latent = optim.Adam(latent_tsf.latent_forecaster.parameters(), lr=1e-3)
    forecaster_epochs = int(os.environ.get("FYP_BASELINE_EPOCHS", "5"))
    print("  Step C: Training Latent PatchTST on frozen state space...")
    for epoch in range(1, forecaster_epochs + 1):
        latent_tsf.latent_forecaster.train()
        l_loss = 0.0
        for bx, by, _ in limit_batches(train_loader):
            bx, by = bx.to(device), by.to(device)
            bx_poisoned = injector.inject_shortcut(bx, is_ood=False)

            with torch.no_grad():
                z_x = latent_tsf.autoencoder.encode(bx_poisoned)
                z_y = latent_tsf.autoencoder.encode(by)

            z_pred = latent_tsf.latent_forecaster(z_x)
            loss = criterion(z_pred, z_y)

            optimizer_latent.zero_grad()
            loss.backward()
            optimizer_latent.step()
            l_loss += loss.item()
        print(
            f"    Forecaster Epoch [{epoch:02d}/{forecaster_epochs:02d}] - "
                f"Latent MSE: {l_loss / batch_count(train_loader):.4f}"
        )

    torch.save(latent_tsf.state_dict(), checkpoint_dir / "latent_tsf.pt")
    print(f"  Saved frozen-AE checkpoint to {checkpoint_dir / 'latent_tsf.pt'}\n")

    print("--- [3/3] Training local IRMv1-PatchTST baseline ---")
    irm_model = IRMPatchTST(in_features=in_features, seq_len=seq_len, pred_len=pred_len).to(device)
    optimizer_irm = optim.Adam(irm_model.parameters(), lr=1e-3, weight_decay=1e-5)

    irm_epochs = int(os.environ.get("FYP_BASELINE_EPOCHS", "5"))
    for epoch in range(1, irm_epochs + 1):
        irm_model.train()
        total_irm_loss = 0.0
        for bx, by, domain_ids in limit_batches(train_loader):
            bx, by, domain_ids = bx.to(device), by.to(device), domain_ids.to(device)
            bx_poisoned = injector.inject_shortcut(bx, is_ood=False)

            irm_res = irm_model.compute_irm_loss(bx_poisoned, by, domain_ids, lambda_irm=1.0)
            loss = irm_res["loss"]

            optimizer_irm.zero_grad()
            loss.backward()
            optimizer_irm.step()
            total_irm_loss += loss.item()
        print(
            f"  Epoch [{epoch:02d}/{irm_epochs:02d}] - Total IRM Loss: "
            f"{total_irm_loss / batch_count(train_loader):.4f} (Risk: {irm_res['risk']:.4f}, "
            f"Penalty: {irm_res['penalty']:.6f})"
        )

    torch.save(irm_model.state_dict(), checkpoint_dir / "irm_patchtst.pt")
    print(f"  Saved IRMv1-PatchTST checkpoint to {checkpoint_dir / 'irm_patchtst.pt'}\n")

    print("=" * 80)
    print("ALL COMPETITOR BASELINES TRAINED AND CHECKPOINTED SUCCESSFULLY.")
    print("=" * 80)


if __name__ == "__main__":
    train_baselines()
