"""Active Causal Guardrail Coordinator."""

import time
import torch
import torch.nn as nn
from .nullspace_patcher import NullSpacePatcher

__all__ = ["ActiveCausalGuard"]


class ActiveCausalGuard(nn.Module):
    def __init__(self, viae, forecaster, hypernet, mc_engine, radar, beta_normal: float = 1.0, beta_tightened: float = 10.0, intervention_projector: torch.Tensor | None = None, tau_ze: float | None = None, monitor_signal: str = "both"):
        super(ActiveCausalGuard, self).__init__()
        self.viae = viae
        self.forecaster = forecaster
        self.hypernet = hypernet
        self.mc_engine = mc_engine
        self.radar = radar
        self.patcher = NullSpacePatcher()
        self.beta_normal = beta_normal
        self.beta_tightened = beta_tightened
        self.d_inv = viae.d_inv
        self.d_e = viae.d_e
        self.tau_ze = tau_ze
        if monitor_signal not in ("both", "mc", "ze", "none"):
            raise ValueError("monitor_signal must be both, mc, ze, or none")
        self.monitor_signal = monitor_signal
        if intervention_projector is not None:
            self.patcher.validate_projection(intervention_projector)
            if intervention_projector.shape[0] != self.d_inv:
                raise ValueError("intervention projector dimension does not match VIAE")
        self.register_buffer("intervention_projector", intervention_projector)

    def forward_stream(self, x_raw: torch.Tensor) -> dict:
        start_total = time.perf_counter()
        device = x_raw.device

        # 1. Deterministic Invariant Encoding
        beta_tensor = torch.tensor([[self.beta_normal]], device=device, dtype=torch.float32)
        modulations = self.hypernet(beta_tensor)

        with torch.no_grad():
            z_inv, _, _, z_e, _, _ = self.viae.encode(x_raw, modulations, deterministic=True)
        ze_energy_per_window = z_e.square().mean(dim=(1, 2))
        ze_alarm_mask = (
            ze_energy_per_window > self.tau_ze
            if self.tau_ze is not None and self.monitor_signal in ("both", "ze")
            else torch.zeros(x_raw.shape[0], device=device, dtype=torch.bool)
        )

        # 2. Hutchinson Topological Radar
        z_curr = z_inv[:, -1, :]
        transition_fn = lambda z: self.forecaster.forward_head(
            torch.cat([z, torch.zeros(z.shape[0], self.forecaster.head_in_dim - z.shape[1], device=device)], dim=-1)
            .unsqueeze(1).repeat(1, self.d_inv, 1)
        )[:, 0, :]

        if self.radar.gamma > 0:
            with torch.enable_grad():
                divergence = self.radar.estimate_divergence(transition_fn, z_curr)
                tau_mc_t = self.radar.compute_adaptive_threshold(divergence)
        else:
            # Fixed-threshold reference until the radar is empirically validated.
            divergence = torch.zeros((), device=device)
            tau_mc_t = self.radar.tau_base

        # 3. Adaptive MC-Dropout Evaluation
        effective_tau_mc = tau_mc_t if self.monitor_signal in ("both", "mc") else float("inf")
        unc_result = self.mc_engine.evaluate_uncertainty(z_inv, tau_mc=effective_tau_mc, force_escalate=ze_alarm_mask)
        is_ood = unc_result["is_ood"]
        ood_mask = unc_result["ood_mask"]
        passes_used = unc_result["passes_used"]
        z_pred_latent = unc_result["mean"]

        repair_applied = False
        repair_latency_ms = 0.0

        if not is_ood:
            # Clean invariant decoding
            with torch.no_grad():
                y_forecast = self.viae.decode(z_pred_latent, None)
        elif self.intervention_projector is not None:
            # Active Causal Repair
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start_repair = time.perf_counter()

            # Re-encode and reforecast under tightened beta. The extra backbone
            # pass is part of repair latency.
            beta_tight = torch.tensor([[self.beta_tightened]], device=device, dtype=torch.float32)
            with torch.no_grad():
                mod_tight = self.hypernet(beta_tight)
                z_inv_tight, _, _, _, _, _ = self.viae.encode(x_raw[ood_mask], mod_tight, deterministic=True)
                z_pred_tight = self.forecaster(z_inv_tight)

            # Project only with a training-derived intervention direction.
            z_repaired = self.patcher.project_latent_trajectory(z_pred_tight, self.intervention_projector)

            with torch.no_grad():
                z_final = z_pred_latent.clone()
                z_final[ood_mask] = z_repaired
                y_forecast = self.viae.decode(z_final, None)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            repair_latency_ms = (time.perf_counter() - start_repair) * 1000.0
            repair_applied = True
        else:
            with torch.no_grad():
                y_forecast = self.viae.decode(z_pred_latent, None)

        total_latency_ms = (time.perf_counter() - start_total) * 1000.0

        return {
            "forecast": y_forecast,
            "is_ood": is_ood,
            "ood_mask": ood_mask,
            "passes_used": passes_used,
            "divergence": divergence.item(),
            "tau_mc_t": tau_mc_t,
            "mean_variance": unc_result["mean_var"],
            "sample_mean_variance": unc_result["sample_mean_var"],
            "ze_energy": ze_energy_per_window.mean().item(),
            "ze_energy_per_window": ze_energy_per_window,
            "ze_alarm": bool(ze_alarm_mask.any().item()),
            "ze_alarm_mask": ze_alarm_mask,
            "monitor_signal": self.monitor_signal,
            "repair_applied": repair_applied,
            "repair_available": self.intervention_projector is not None,
            "repair_latency_ms": repair_latency_ms,
            "total_latency_ms": total_latency_ms
        }
