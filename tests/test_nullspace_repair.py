"""Phase 4 verification: Active Causal Guard & latent null-space repair."""

from __future__ import annotations

import torch
import pytest

from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage2_forecaster.hutchinson_radar import HutchinsonTopologicalRadar
from src.stage2_forecaster.mc_dropout_engine import AdaptiveMCDropoutEngine
from src.stage2_forecaster.patchtst_module import LatentPatchTST
from src.stage3_causal_guard.causal_guardrail import ActiveCausalGuard
from src.stage3_causal_guard.nullspace_patcher import NullSpacePatcher


def test_latent_projection_shape_and_idempotence():
    patcher = NullSpacePatcher()
    torch.manual_seed(7)
    z_clean = torch.randn(8, 12, 4)
    direction = torch.tensor([1.0, -2.0, 0.5, 0.0])
    z_corrupted = z_clean + direction
    p_inv = patcher.fit_from_interventions(z_clean, z_corrupted)
    assert p_inv.shape == (4, 4)
    assert torch.allclose(p_inv @ p_inv, p_inv, atol=1e-5)
    assert torch.allclose(p_inv, p_inv.T, atol=1e-5)
    assert torch.linalg.vector_norm(p_inv @ direction) < 1e-5
    assert torch.allclose(p_inv @ torch.tensor([0.0, 0.0, 0.0, 1.0]),
                          torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-5)


def test_project_latent_trajectory():
    patcher = NullSpacePatcher()
    z_pred = torch.randn(2, 96, 16, dtype=torch.float32)
    p_inv = torch.eye(16, dtype=torch.float32)
    z_rep = patcher.project_latent_trajectory(z_pred, p_inv)
    assert torch.allclose(z_rep, z_pred)
    assert z_rep.shape == z_pred.shape


def test_rejects_unmeasured_or_nonorthogonal_projector():
    patcher = NullSpacePatcher()
    with pytest.raises(ValueError, match="no measurable"):
        patcher.fit_from_interventions(torch.zeros(2, 3, 4), torch.zeros(2, 3, 4))
    with pytest.raises(ValueError, match="idempotent"):
        patcher.validate_projection(torch.diag(torch.tensor([0.5, 1.0])))


def test_stage3_guard_pipeline():
    batch_size = 8
    seq_len = 96
    pred_len = 96
    in_features = 7
    d_inv = 16
    d_e = 4
    hidden_dim = 64

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hypernet = HypernetworkController(modulation_dims=[hidden_dim], hidden_dim=64).to(device)
    viae = ActiveVIAE(
        in_features=in_features, seq_len=seq_len, d_inv=d_inv, d_e=d_e, hidden_dim=hidden_dim
    ).to(device)
    forecaster = LatentPatchTST(
        seq_len=seq_len, pred_len=pred_len, d_inv=d_inv, patch_len=16, stride=8, d_model=64
    ).to(device)
    radar = HutchinsonTopologicalRadar(tau_base=0.05, gamma=2.0).to(device)
    mc_engine = AdaptiveMCDropoutEngine(forecaster, s_base=10, s_max=30)

    guard = ActiveCausalGuard(
        viae=viae,
        forecaster=forecaster,
        hypernet=hypernet,
        mc_engine=mc_engine,
        radar=radar,
        intervention_projector=torch.diag(torch.tensor([0.0] + [1.0] * (d_inv - 1), device=device)),
    ).to(device)

    x_clean = torch.randn(batch_size, seq_len, in_features, device=device, dtype=torch.float32)

    radar.tau_base = 100.0
    res_normal = guard.forward_stream(x_clean)
    assert not res_normal["repair_applied"]
    assert res_normal["forecast"].shape == (batch_size, pred_len, in_features)
    assert "mean_variance" in res_normal

    guard.radar.tau_base = 1e-6
    res_repaired = guard.forward_stream(x_clean)
    assert res_repaired["repair_applied"]
    assert res_repaired["forecast"].shape == (batch_size, pred_len, in_features)


def test_guard_repairs_only_flagged_window():
    torch.manual_seed(4)
    d_inv, hidden_dim = 4, 16
    viae = ActiveVIAE(in_features=7, seq_len=12, d_inv=d_inv, d_e=2, hidden_dim=hidden_dim).eval()
    hypernet = HypernetworkController(modulation_dims=[hidden_dim], hidden_dim=16).eval()
    forecaster = LatentPatchTST(seq_len=12, pred_len=12, d_inv=d_inv,
                                patch_len=4, stride=2, d_model=16).eval()
    radar = HutchinsonTopologicalRadar(tau_base=1.0, gamma=0.0)
    latent_forecast = torch.randn(2, 12, d_inv)

    class FixedGate:
        def evaluate_uncertainty(self, z, tau_mc, force_escalate):
            return {"mean": latent_forecast, "is_ood": True,
                    "ood_mask": torch.tensor([True, False]), "passes_used": 3,
                    "mean_var": 0.0, "sample_mean_var": torch.zeros(2)}

    projector = torch.diag(torch.tensor([0.0, 1.0, 1.0, 1.0]))
    guard = ActiveCausalGuard(viae, forecaster, hypernet, FixedGate(), radar,
                              intervention_projector=projector, monitor_signal="mc")
    result = guard.forward_stream(torch.randn(2, 12, 7))
    expected_untouched = viae.decode(latent_forecast, None)[1]
    assert result["ood_mask"].tolist() == [True, False]
    assert torch.allclose(result["forecast"][1], expected_untouched, atol=1e-6)
