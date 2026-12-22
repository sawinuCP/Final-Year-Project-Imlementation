"""Stage 2: Training Latent Forecaster on Purified Invariant Manifold."""

from _project_root import setup, limit_batches, batch_count

setup()

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from src.evaluation.metrics import binary_detection_metrics
from torch.utils.data import DataLoader, Subset

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage2_forecaster.patchtst_module import LatentPatchTST
from src.stage2_forecaster.mc_dropout_engine import AdaptiveMCDropoutEngine


def train_stage2():
    print("=" * 80)
    print("STAGE 2: Latent Forecasting on Purified Invariant Manifold")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = Path(os.environ.get("FYP_CHECKPOINT_DIR", "checkpoints"))
    torch.manual_seed(int(os.environ.get("FYP_SEED", "42")))
    ckpt = torch.load(checkpoint_dir / "stage1_viae.pt", map_location=device)
    if ckpt.get("format_version") != 2:
        raise RuntimeError("Stage 1 checkpoint is not v2; retrain Stage 1 first")
    hidden_dim, d_inv, d_e = 64, 16, 4

    viae = ActiveVIAE(in_features=7, seq_len=96, d_inv=d_inv, d_e=d_e, hidden_dim=hidden_dim).to(device)
    viae.load_state_dict(ckpt["viae_state_dict"])
    viae.pica.u_null.copy_(ckpt["u_null"])
    viae.pica.u_spur.copy_(ckpt["u_spur"])
    viae.eval()

    hypernet = HypernetworkController(modulation_dims=[hidden_dim], hidden_dim=64).to(device)
    hypernet.load_state_dict(ckpt["hypernet_state_dict"])
    hypernet.eval()

    train_dataset = ETTh1Dataset(root_path="data/raw/ETTh1.csv", flag='train', size=(96, 96), features="M")
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, drop_last=True)
    val_dataset = ETTh1Dataset(root_path="data/raw/ETTh1.csv", flag='val', size=(96, 96), features="M")
    # Chronological calibration half; the later validation half is reserved
    # for development evaluation, with a full window+horizon gap.
    calibration_count = len(val_dataset) // 2
    threshold_end = len(val_dataset) // 4
    selection_start = threshold_end + val_dataset.seq_len + val_dataset.pred_len
    if selection_start >= calibration_count:
        raise ValueError("validation split too short for threshold/selection separation")
    threshold_loader = DataLoader(Subset(val_dataset, range(threshold_end)), batch_size=32, shuffle=False)
    selection_loader = DataLoader(Subset(val_dataset, range(selection_start, calibration_count)), batch_size=32, shuffle=False)

    injector = build_shortcut_injector()
    forecaster = LatentPatchTST(seq_len=96, pred_len=96, d_inv=d_inv, patch_len=16, stride=8, d_model=64, dropout=0.15).to(device)
    optimizer = optim.Adam(forecaster.parameters(), lr=5e-4, weight_decay=1e-5)
    criterion = nn.MSELoss()

    epochs = int(os.environ.get("FYP_STAGE2_EPOCHS", "15"))
    mod_normal = hypernet(torch.tensor([[1.0]], device=device))

    for epoch in range(1, epochs + 1):
        forecaster.train()
        epoch_loss = 0.0

        for bx, by, _ in limit_batches(train_loader):
            bx, by = bx.to(device), by.to(device)
            bx_p = injector.inject_shortcut(bx, is_ood=False)

            with torch.no_grad():
                z_x, _, _, _, _, _ = viae.encode(bx_p, mod_normal, deterministic=True)
                z_y, _, _, _, _, _ = viae.encode(by, mod_normal, deterministic=True)

            pred_z = forecaster(z_x)
            loss = criterion(pred_z, z_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f"Epoch [{epoch:02d}/{epochs:02d}] - Latent Forecaster MSE: {epoch_loss / batch_count(train_loader):.4f}")

    torch.save(forecaster.state_dict(), checkpoint_dir / "stage2_patchtst.pt")
    print("\nSaved Stage 2 checkpoint.")

    # Calibration on clean validation mean variance
    print("\nCalibrating fixed gates on ID-artifact validation inputs (95th percentile)...")
    forecaster.eval()
    mc_engine = AdaptiveMCDropoutEngine(forecaster, s_base=10, s_max=30)
    def collect_scores(loader):
        variances = {"id": [], "ood": []}
        energies = {"id": [], "ood": []}
        for batch_index, (bx, _, _) in enumerate(limit_batches(loader)):
            for setting, shifted in (("id", False), ("ood", True)):
                bx_eval = injector.inject_shortcut(bx.to(device), is_ood=shifted)
                with torch.no_grad():
                    z_val, _, _, z_e_val, _, _ = viae.encode(bx_eval, mod_normal, deterministic=True)
                torch.manual_seed(1000 + batch_index)
                res = mc_engine.evaluate_uncertainty(z_val, tau_mc=1e9)
                variances[setting].extend(res["sample_mean_var"].cpu().tolist())
                energies[setting].extend(z_e_val.square().mean(dim=(1, 2)).cpu().tolist())
        return variances, energies

    threshold_variances, threshold_energies = collect_scores(threshold_loader)
    selection_variances, selection_energies = collect_scores(selection_loader)
    tau_base = float(np.percentile(threshold_variances["id"], 95))
    tau_ze = float(np.percentile(threshold_energies["id"], 95))
    labels = np.r_[np.zeros(len(selection_variances["id"])), np.ones(len(selection_variances["ood"]))]
    auc_mc = binary_detection_metrics(labels, selection_variances["id"] + selection_variances["ood"])["auroc"]
    auc_ze = binary_detection_metrics(labels, selection_energies["id"] + selection_energies["ood"])["auroc"]
    best_signal = "mc" if auc_mc >= auc_ze else "ze"
    monitor_signal = best_signal if max(auc_mc, auc_ze) >= 0.60 else "none"
    print(f"Calibrated tau_base: {tau_base:.8f}")
    print(f"Calibrated tau_ze: {tau_ze:.8f}")
    print(f"Separated selection AUROC: MC={auc_mc:.3f}, Z_e={auc_ze:.3f}; selected={monitor_signal}")
    with open(checkpoint_dir / "calibration_stats.json", "w") as f:
        json.dump({"tau_base": tau_base, "tau_ze": tau_ze, "quantile": 0.95,
                   "radar_gamma": 0.0, "monitor_signal": monitor_signal,
                   "calibration_auc_mc": auc_mc, "calibration_auc_ze": auc_ze,
                   "threshold_windows_per_setting": len(threshold_variances["id"]),
                   "selection_windows_per_setting": len(selection_variances["id"])}, f, indent=4)


if __name__ == "__main__":
    train_stage2()
