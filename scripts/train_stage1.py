"""Stage 1: Training Factorized Invariant VIAE on ETTh1."""

from _project_root import setup, limit_batches, batch_count

setup()

import os
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage1_state_constructor.crib_loss import CRIBLoss
from src.stage3_causal_guard.nullspace_patcher import NullSpacePatcher


def train_stage1():
    print("=" * 80)
    print("STAGE 1: Factorized Invariant Representation Training")
    print("=" * 80)

    checkpoint_dir = Path(os.environ.get("FYP_CHECKPOINT_DIR", "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(os.environ.get("FYP_SEED", "42")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Precision: torch.float32\n")

    train_dataset = ETTh1Dataset(root_path="data/raw/ETTh1.csv", flag='train', size=(96, 96), features="M")
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, drop_last=True)
    in_features, seq_len, d_inv, d_e, hidden_dim = 7, 96, 16, 4, 64

    # Fit PICA
    chunk_size = len(train_dataset.data_x) // 2
    x_chunk1 = torch.tensor(train_dataset.data_x[:chunk_size], dtype=torch.float32)
    x_chunk2 = torch.tensor(train_dataset.data_x[chunk_size:], dtype=torch.float32)

    viae = ActiveVIAE(in_features=in_features, seq_len=seq_len, d_inv=d_inv, d_e=d_e, hidden_dim=hidden_dim).to(device)
    viae.pica.fit(x_chunk1, x_chunk2)
    print("PICA null-space matrix initialized (6 invariant dims, 1 spurious dim).")

    hypernet = HypernetworkController(modulation_dims=[hidden_dim], hidden_dim=64).to(device)
    crib_loss_fn = CRIBLoss(d_inv=d_inv, gamma_consistency=0.5, lambda_res=0.2).to(device)
    injector = build_shortcut_injector()

    optimizer = optim.Adam(
        list(viae.parameters()) + list(hypernet.parameters()) + list(crib_loss_fn.parameters()),
        lr=1e-3, weight_decay=1e-5,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    epochs = int(os.environ.get("FYP_STAGE1_EPOCHS", "20"))
    for epoch in range(1, epochs + 1):
        viae.train()
        hypernet.train()
        total_loss, total_recon_inv = 0.0, 0.0

        for bx, by, domain_ids in limit_batches(train_loader):
            bx, by, domain_ids = bx.to(device), by.to(device), domain_ids.to(device)
            # Inject training shortcut
            bx_poisoned = injector.inject_shortcut(bx, is_ood=False)
            # The clean invariant target is extracted via PICA
            bx_inv_target = viae.pica.project_invariant(bx)

            log_beta = torch.empty(1, 1, device=device).uniform_(-2.0, 2.0)
            beta_val = torch.exp(log_beta).item()
            modulations = hypernet(torch.tensor([[beta_val]], device=device, dtype=torch.float32))

            out_clean = viae(bx_poisoned, modulations)
            noise = torch.randn_like(bx_poisoned) * 0.05
            out_perturbed = viae(bx_poisoned + noise, modulations)

            losses = crib_loss_fn(out_clean, out_perturbed, bx_poisoned, bx_inv_target, beta=beta_val, domain_labels=domain_ids)
            optimizer.zero_grad()
            losses["loss"].backward()
            optimizer.step()

            total_loss += losses["loss"].item()
            total_recon_inv += losses["recon_inv"].item()

        avg_loss = total_loss / batch_count(train_loader)
        avg_recon_inv = total_recon_inv / batch_count(train_loader)
        lr = optimizer.param_groups[0]['lr']
        print(f"Epoch [{epoch:02d}/{epochs:02d}] - Loss: {avg_loss:.4f} | Recon_Inv MSE: {avg_recon_inv:.4f} | LR: {lr:.6f}")
        scheduler.step(avg_loss)

    # Fit the shortcut-sensitive direction using paired observed training
    # windows. No validation/test windows or future labels are involved.
    viae.eval()
    hypernet.eval()
    paired_clean, paired_corrupted = [], []
    with torch.no_grad():
        mod_normal = hypernet(torch.tensor([[1.0]], device=device))
        for bx, _, _ in limit_batches(DataLoader(train_dataset, batch_size=32, shuffle=False)):
            bx = bx.to(device)
            bx_corrupted = injector.inject_shortcut(bx, is_ood=False)
            z_clean, *_ = viae.encode(bx, mod_normal, deterministic=True)
            z_corrupted, *_ = viae.encode(bx_corrupted, mod_normal, deterministic=True)
            paired_clean.append(z_clean.cpu())
            paired_corrupted.append(z_corrupted.cpu())
    intervention_projector = NullSpacePatcher().fit_from_interventions(
        torch.cat(paired_clean), torch.cat(paired_corrupted), rank=1
    )
    NullSpacePatcher.validate_projection(intervention_projector)

    torch.save({
        "viae_state_dict": viae.state_dict(),
        "hypernet_state_dict": hypernet.state_dict(),
        "u_null": viae.pica.u_null,
        "u_spur": viae.pica.u_spur,
        "intervention_projector": intervention_projector,
        "markov_prior_state_dict": crib_loss_fn.markov_prior.state_dict(),
        "format_version": 2,
    }, checkpoint_dir / "stage1_viae.pt")
    print("\nStage 1 checkpoint saved.")


if __name__ == "__main__":
    train_stage1()
