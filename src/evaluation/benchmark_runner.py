"""Empirical SOTA Benchmark Harness."""

import os
import json
import time
from pathlib import Path
import torch
import numpy as np
import yaml
from torch.utils.data import DataLoader, Subset

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import SyntheticShortcutInjector, build_shortcut_injector
from src.evaluation.metrics import EvaluationMetrics, binary_detection_metrics

from src.baselines.erm_patchtst import ERMPatchTST
from src.baselines.latent_tsf import LatentTSFModel
from src.baselines.irm_patchtst import IRMPatchTST
from src.baselines.cross_channel_mlp import CrossChannelMLP
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage2_forecaster.patchtst_module import LatentPatchTST
from src.stage2_forecaster.hutchinson_radar import HutchinsonTopologicalRadar
from src.stage2_forecaster.mc_dropout_engine import AdaptiveMCDropoutEngine
from src.stage3_causal_guard.causal_guardrail import ActiveCausalGuard

__all__ = ["BenchmarkRunner"]


def summarize_monitor_signal(id_scores, shifted_scores, threshold):
    """Report discrimination and threshold rates even when the live gate is off."""
    labels = [0] * len(id_scores) + [1] * len(shifted_scores)
    result = binary_detection_metrics(labels, id_scores + shifted_scores)
    result["id_windows"] = len(id_scores)
    result["shifted_windows"] = len(shifted_scores)
    result["threshold"] = threshold
    if threshold is not None:
        result["id_above_threshold_percent"] = 100 * float(np.mean(np.asarray(id_scores) > threshold))
        result["shifted_above_threshold_percent"] = 100 * float(np.mean(np.asarray(shifted_scores) > threshold))
    return result


class BenchmarkRunner:
    def __init__(self, config_path: str = "configs/data/etth1.yaml", device: str = None, split: str = "val"):
        if split not in ("val", "test"):
            raise ValueError("benchmark split must be val or test")
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.metrics = EvaluationMetrics()
        self.config_path = config_path
        self.checkpoint_dir = Path(os.environ.get("FYP_CHECKPOINT_DIR", "checkpoints"))
        self.split = split

    def load_eval_loader(self):
        with open(self.config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["data"]
        test_dataset = ETTh1Dataset(
            root_path=cfg["raw_path"], flag=self.split,
            size=(cfg["seq_len"], cfg["pred_len"]), features=cfg["features"],
            target=cfg["target_col"], data_url=cfg.get("data_url"),
            split_ratios=tuple(cfg["split_ratios"]),
            split_policy=cfg.get("split_policy", "ett_standard"),
        )
        if self.split == "val":
            first_eval_index = len(test_dataset) // 2 + cfg["seq_len"] + cfg["pred_len"]
            if first_eval_index >= len(test_dataset):
                raise ValueError("validation split too short for calibration/evaluation separation")
            eval_dataset = Subset(test_dataset, range(first_eval_index, len(test_dataset)))
        else:
            eval_dataset = test_dataset
        loader = DataLoader(eval_dataset, batch_size=cfg["batch_size"], shuffle=False)
        injector = build_shortcut_injector()
        return loader, injector

    def evaluate_model(self, model_name: str, predict_fn, loader: DataLoader, injector: SyntheticShortcutInjector, is_ood: bool = False, max_batches: int | None = None) -> dict:
        if max_batches is None and os.environ.get("FYP_MAX_BATCHES"):
            max_batches = int(os.environ["FYP_MAX_BATCHES"])
        latencies = []
        repair_triggers, ood_flags, total_windows = 0, 0, 0
        monitor_scores = []
        mc_scores, ze_scores = [], []
        squared_error_sum, absolute_error_sum, element_count = 0.0, 0.0, 0
        ot_squared_error_sum, ot_absolute_error_sum, ot_count = 0.0, 0.0, 0

        for i, (bx, by, _) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            bx, by = bx.to(self.device), by.to(self.device)
            bx_eval = injector.inject_shortcut(bx, is_ood=is_ood)

            # Paired stochastic runs use the same dropout seed per batch.
            torch.manual_seed(1000 + i)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(1000 + i)
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                pred, res_dict = predict_fn(bx_eval)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) * 1000.0

            latencies.append(lat_ms)
            total_windows += bx.shape[0]

            flag_mask = res_dict.get("ood_mask")
            if flag_mask is not None:
                ood_flags += int(flag_mask.sum().item())
                if res_dict.get("repair_applied", False):
                    repair_triggers += int(flag_mask.sum().item())
            signal = res_dict.get("monitor_signal")
            if "sample_mean_variance" in res_dict and "ze_energy_per_window" in res_dict:
                mc_scores.extend(res_dict["sample_mean_variance"].detach().cpu().tolist())
                ze_scores.extend(res_dict["ze_energy_per_window"].detach().cpu().tolist())
            if signal in ("mc", "ze", "none"):
                if signal == "mc":
                    scores = res_dict["sample_mean_variance"]
                elif signal == "ze":
                    scores = res_dict["ze_energy_per_window"]
                else:
                    scores = torch.zeros(bx.shape[0], device=self.device)
                monitor_scores.extend(scores.detach().cpu().tolist())

            error = pred.float() - by.float()
            squared_error_sum += error.square().sum().item()
            absolute_error_sum += error.abs().sum().item()
            element_count += error.numel()
            ot_error = error[..., -1]
            ot_squared_error_sum += ot_error.square().sum().item()
            ot_absolute_error_sum += ot_error.abs().sum().item()
            ot_count += ot_error.numel()

        return {
            "Model": model_name,
            "Setting": "OOD (Shifted)" if is_ood else "In-Distribution",
            "MSE": float(squared_error_sum / element_count),
            "MAE": float(absolute_error_sum / element_count),
            "OT_MSE": float(ot_squared_error_sum / ot_count),
            "OT_MAE": float(ot_absolute_error_sum / ot_count),
            "Mean_Latency_ms": float(np.mean(latencies)),
            "Windows": total_windows,
            "OOD_Flag_Rate": float(ood_flags / max(1, total_windows)) * 100.0,
            "Repair_Trigger_Rate": float(repair_triggers / max(1, total_windows)) * 100.0,
            "_monitor_scores": monitor_scores,
            "_mc_scores": mc_scores,
            "_ze_scores": ze_scores,
        }

    def run_full_comparative_benchmark(self, output_file: str = "benchmark_results.json"):
        required = [
            self.checkpoint_dir / "stage1_viae.pt",
            self.checkpoint_dir / "stage2_patchtst.pt",
            self.checkpoint_dir / "baselines/erm_patchtst.pt",
            self.checkpoint_dir / "baselines/latent_tsf.pt",
            self.checkpoint_dir / "baselines/irm_patchtst.pt",
            self.checkpoint_dir / "baselines/cross_channel_mlp.pt",
            self.checkpoint_dir / "training_shift_projector.pt",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError("Train v2 models before benchmarking. Missing: " + ", ".join(missing))
        s1_ckpt = torch.load(required[0], map_location=self.device)
        if s1_ckpt.get("format_version") != 2 or "intervention_projector" not in s1_ckpt:
            raise RuntimeError("Stage 1 checkpoint is incompatible with v2. Rerun Stage 1 and Stage 2 training.")
        print("\n" + "=" * 90)
        print(f"RUNNING ETTh1 {self.split.upper()} COMPARISON ON LOCAL CHECKPOINTS")
        print("=" * 90)

        loader, injector = self.load_eval_loader()
        in_features, seq_len, pred_len = 7, 96, 96
        hidden_dim, d_inv, d_e = 64, 16, 4

        # 1. Baseline: ERM
        erm_model = ERMPatchTST(in_features=in_features, seq_len=seq_len, pred_len=pred_len).to(self.device)
        erm_model.load_state_dict(torch.load(self.checkpoint_dir / "baselines/erm_patchtst.pt", map_location=self.device))
        erm_model.eval()
        predict_erm = lambda x: (erm_model(x), {"mean_variance": 0.015, "repair_applied": False})

        mixing_model = CrossChannelMLP(seq_len=seq_len, pred_len=pred_len, channels=in_features).to(self.device)
        mixing_model.load_state_dict(torch.load(self.checkpoint_dir / "baselines/cross_channel_mlp.pt", map_location=self.device))
        mixing_model.eval()
        predict_mixing = lambda x: (mixing_model(x), {})

        # 2. Baseline: LatentTSF
        latent_tsf = LatentTSFModel(in_features=in_features, seq_len=seq_len, pred_len=pred_len, d_latent=8).to(self.device)
        latent_tsf.load_state_dict(torch.load(self.checkpoint_dir / "baselines/latent_tsf.pt", map_location=self.device))
        latent_tsf.freeze_autoencoder()
        latent_tsf.latent_forecaster.eval()
        predict_latent_tsf = lambda x: (latent_tsf(x), {"mean_variance": 0.020, "repair_applied": False})

        # 3. Baseline: IRM-PatchTST
        irm_model = IRMPatchTST(in_features=in_features, seq_len=seq_len, pred_len=pred_len).to(self.device)
        irm_model.load_state_dict(torch.load(self.checkpoint_dir / "baselines/irm_patchtst.pt", map_location=self.device))
        irm_model.eval()
        predict_irm = lambda x: (irm_model(x), {"mean_variance": 0.025, "repair_applied": False})

        # 4 & 5. Proposed: CausalTSF-Repair
        viae = ActiveVIAE(in_features=in_features, seq_len=seq_len, d_inv=d_inv, d_e=d_e, hidden_dim=hidden_dim).to(self.device)
        viae.load_state_dict(s1_ckpt["viae_state_dict"])
        viae.pica.u_null.copy_(s1_ckpt["u_null"])
        if "u_spur" in s1_ckpt:
            viae.pica.u_spur.copy_(s1_ckpt["u_spur"])
        viae.eval()

        hypernet = HypernetworkController(modulation_dims=[hidden_dim], hidden_dim=64).to(self.device)
        hypernet.load_state_dict(s1_ckpt["hypernet_state_dict"])
        hypernet.eval()

        forecaster = LatentPatchTST(seq_len=seq_len, pred_len=pred_len, d_inv=d_inv, patch_len=16, stride=8, d_model=64).to(self.device)
        forecaster.load_state_dict(torch.load(self.checkpoint_dir / "stage2_patchtst.pt", map_location=self.device))
        forecaster.eval()

        tau_base = 0.0001
        tau_ze = None
        radar_gamma = 0.0
        monitor_signal = "none"
        if (self.checkpoint_dir / "calibration_stats.json").exists():
            with open(self.checkpoint_dir / "calibration_stats.json", "r") as f:
                calibration = json.load(f)
                tau_base = calibration.get("tau_base", 0.0001)
                tau_ze = calibration.get("tau_ze")
                radar_gamma = calibration.get("radar_gamma", 0.0)
                monitor_signal = calibration.get("monitor_signal", "none")

        radar = HutchinsonTopologicalRadar(tau_base=tau_base, gamma=radar_gamma).to(self.device)
        mc_engine = AdaptiveMCDropoutEngine(forecaster, s_base=10, s_max=30)
        guard = ActiveCausalGuard(
            viae, forecaster, hypernet, mc_engine, radar,
            intervention_projector=s1_ckpt["intervention_projector"].to(self.device),
            tau_ze=tau_ze,
            monitor_signal=monitor_signal,
        ).to(self.device)
        guard_no_repair = ActiveCausalGuard(viae, forecaster, hypernet, mc_engine, radar,
                                           tau_ze=tau_ze, monitor_signal=monitor_signal).to(self.device)
        guard_beta_only = ActiveCausalGuard(
            viae, forecaster, hypernet, mc_engine, radar,
            intervention_projector=torch.eye(d_inv, device=self.device),
            tau_ze=tau_ze, monitor_signal=monitor_signal,
        ).to(self.device)
        shift_record = torch.load(self.checkpoint_dir / "training_shift_projector.pt", map_location=self.device)
        if shift_record["sensor_loss"] != (os.environ.get("FYP_SENSOR_LOSS", "0") == "1"):
            raise RuntimeError("Training-shift projector sensor-loss protocol does not match this benchmark run")
        if shift_record.get("cue_mode", "add") != os.environ.get("FYP_CUE_MODE", "add"):
            raise RuntimeError("Training-shift projector cue protocol does not match this benchmark run")
        shift_projector_name = (
            "CausalTSF-Repair (Shift Projector)"
            if shift_record["shift_mode"] == os.environ.get("FYP_SHIFT_MODE", "inversion")
            and (shift_record["shift_mode"] != "circular_shift" or shift_record.get("shift_steps", 48) == int(os.environ.get("FYP_CIRCULAR_SHIFT_STEPS", "48")))
            else "CausalTSF-Repair (Transfer Shift Projector)"
        )
        guard_shift_projector = ActiveCausalGuard(
            viae, forecaster, hypernet, mc_engine, radar,
            intervention_projector=shift_record["projector"],
            tau_ze=tau_ze, monitor_signal=monitor_signal,
        ).to(self.device)

        def predict_causal_no_repair(x):
            res = guard_no_repair.forward_stream(x)
            return res["forecast"], res

        def predict_causal_full(x):
            res = guard.forward_stream(x)
            return res["forecast"], res

        def predict_causal_beta_only(x):
            res = guard_beta_only.forward_stream(x)
            return res["forecast"], res

        def predict_causal_shift_projector(x):
            res = guard_shift_projector.forward_stream(x)
            return res["forecast"], res

        def predict_cue_neutralized(x):
            res = guard_no_repair.forward_stream(x)
            mask = res["ood_mask"]
            if mask.any():
                x_neutral = x[mask].clone()
                x_neutral[:, :, injector.channel_idx] = 0.0
                with torch.no_grad():
                    modulation = hypernet(torch.tensor([[1.0]], device=self.device))
                    z_neutral = viae.encode(x_neutral, modulation, deterministic=True)[0]
                    neutral_forecast = viae.decode(forecaster(z_neutral), None)
                    forecast = res["forecast"].clone()
                    forecast[mask] = neutral_forecast
                res["forecast"] = forecast
                res["repair_applied"] = True
            return res["forecast"], res

        def predict_robust_ot_fallback(x):
            res = guard_no_repair.forward_stream(x)
            mask = res["ood_mask"]
            if mask.any():
                with torch.no_grad():
                    fallback_ot = erm_model(x[mask])[..., -1]
                    forecast = res["forecast"].clone()
                    forecast[mask, :, -1] = fallback_ot
                res["forecast"] = forecast
                res["repair_applied"] = True
            return res["forecast"], res

        raw_detector_path = self.checkpoint_dir.parent / "raw_detector_comparison.json"
        if raw_detector_path.exists():
            raw_detector = json.loads(raw_detector_path.read_text(encoding="utf-8"))
            if raw_detector["sensor_loss"] != (os.environ.get("FYP_SENSOR_LOSS", "0") == "1") or raw_detector["shift_mode"] != os.environ.get("FYP_SHIFT_MODE", "inversion") or raw_detector["cue_mode"] != os.environ.get("FYP_CUE_MODE", "add") or raw_detector.get("shift_steps", 48) != int(os.environ.get("FYP_CIRCULAR_SHIFT_STEPS", "48")):
                raise RuntimeError("Raw detector calibration protocol does not match benchmark")
            raw_score_name = raw_detector["selected_on_separate_validation_segment"]
            raw_cutoff = raw_detector["scores"][raw_score_name]["id_95th_threshold"]

            def raw_detector_mask(x):
                cue = x[..., injector.channel_idx]
                raw_score = (cue - torch.roll(cue, shifts=1, dims=1)).square().mean(dim=1) if raw_score_name == "cue_difference_energy" else cue.square().mean(dim=1)
                return raw_score > raw_cutoff

            def predict_raw_detector_fallback(x):
                mask = raw_detector_mask(x)
                with torch.no_grad():
                    modulation = hypernet(torch.tensor([[1.0]], device=self.device))
                    z = viae.encode(x, modulation, deterministic=True)[0]
                    forecast = viae.decode(forecaster(z), None)
                    if mask.any():
                        forecast = forecast.clone()
                        forecast[mask, :, -1] = erm_model(x[mask])[..., -1]
                return forecast, {"ood_mask": mask, "repair_applied": bool(mask.any().item())}

            def predict_raw_detector_shift_projector(x):
                mask = raw_detector_mask(x)
                with torch.no_grad():
                    modulation = hypernet(torch.tensor([[1.0]], device=self.device))
                    z = viae.encode(x, modulation, deterministic=True)[0]
                    latent_forecast = forecaster(z)
                    if mask.any():
                        tight_modulation = hypernet(torch.tensor([[10.0]], device=self.device))
                        tight_z = viae.encode(x[mask], tight_modulation, deterministic=True)[0]
                        latent_forecast = latent_forecast.clone()
                        latent_forecast[mask] = forecaster(tight_z) @ shift_record["projector"]
                    forecast = viae.decode(latent_forecast, None)
                return forecast, {"ood_mask": mask, "repair_applied": bool(mask.any().item())}

        benchmarks = [
            self.evaluate_model("Standard ERM PatchTST", predict_erm, loader, injector, is_ood=False),
            self.evaluate_model("Standard ERM PatchTST", predict_erm, loader, injector, is_ood=True),
            self.evaluate_model("Channel-mixing ERM control", predict_mixing, loader, injector, is_ood=False),
            self.evaluate_model("Channel-mixing ERM control", predict_mixing, loader, injector, is_ood=True),
            self.evaluate_model("Local frozen-AE baseline", predict_latent_tsf, loader, injector, is_ood=True),
            self.evaluate_model("IRMv1-PatchTST baseline", predict_irm, loader, injector, is_ood=True),
            self.evaluate_model("CausalTSF-Repair (No Repair)", predict_causal_no_repair, loader, injector, is_ood=True),
            self.evaluate_model("CausalTSF-Repair (No Repair)", predict_causal_no_repair, loader, injector, is_ood=False),
            self.evaluate_model("CausalTSF-Repair (Beta Only)", predict_causal_beta_only, loader, injector, is_ood=True),
            self.evaluate_model("CausalTSF-Repair (Beta Only)", predict_causal_beta_only, loader, injector, is_ood=False),
            self.evaluate_model("CausalTSF-Repair (Cue Neutralized)", predict_cue_neutralized, loader, injector, is_ood=True),
            self.evaluate_model("CausalTSF-Repair (Cue Neutralized)", predict_cue_neutralized, loader, injector, is_ood=False),
            self.evaluate_model("CausalTSF-Repair (Robust OT Fallback)", predict_robust_ot_fallback, loader, injector, is_ood=True),
            self.evaluate_model("CausalTSF-Repair (Robust OT Fallback)", predict_robust_ot_fallback, loader, injector, is_ood=False),
            self.evaluate_model(shift_projector_name, predict_causal_shift_projector, loader, injector, is_ood=True),
            self.evaluate_model(shift_projector_name, predict_causal_shift_projector, loader, injector, is_ood=False),
            self.evaluate_model("CausalTSF-Repair (Proposed)", predict_causal_full, loader, injector, is_ood=True),
            self.evaluate_model("CausalTSF-Repair (Proposed)", predict_causal_full, loader, injector, is_ood=False),
        ]
        if raw_detector_path.exists():
            benchmarks.extend([
                self.evaluate_model("Raw Detector + Robust OT Fallback", predict_raw_detector_fallback, loader, injector, is_ood=True),
                self.evaluate_model("Raw Detector + Robust OT Fallback", predict_raw_detector_fallback, loader, injector, is_ood=False),
                self.evaluate_model("Raw Detector + Shift Projector", predict_raw_detector_shift_projector, loader, injector, is_ood=True),
                self.evaluate_model("Raw Detector + Shift Projector", predict_raw_detector_shift_projector, loader, injector, is_ood=False),
            ])

        proposed_id = next(b for b in benchmarks if b["Model"] == "CausalTSF-Repair (Proposed)" and b["Setting"] == "In-Distribution")
        proposed_ood = next(b for b in benchmarks if b["Model"] == "CausalTSF-Repair (Proposed)" and b["Setting"] == "OOD (Shifted)")
        id_scores = proposed_id["_monitor_scores"]
        ood_scores = proposed_ood["_monitor_scores"]
        labels = [0] * len(id_scores) + [1] * len(ood_scores)
        scores = id_scores + ood_scores
        monitor_metrics = {
            "split": self.split,
            "selected_signal": monitor_signal,
            "id_windows": len(id_scores),
            "shifted_windows": len(ood_scores),
            "selected_signal_metrics": binary_detection_metrics(labels, scores) if monitor_signal != "none" else None,
            "candidate_scores": {
                "mc": summarize_monitor_signal(proposed_id["_mc_scores"], proposed_ood["_mc_scores"], tau_base),
                "ze": summarize_monitor_signal(proposed_id["_ze_scores"], proposed_ood["_ze_scores"], tau_ze),
            },
            "false_alarm_rate_percent": proposed_id["OOD_Flag_Rate"],
            "shift_detection_rate_percent": proposed_ood["OOD_Flag_Rate"],
            "note": "Candidate AUROC/AUPRC use raw scores even if the live gate is disabled. Threshold rates are offline diagnostics, not live alarms. MC scores may use more passes for escalated windows. Paired synthetic validation is exploratory, not causal ground truth.",
        }
        monitor_file = Path(output_file).with_name(Path(output_file).stem.replace("_results", "_monitor_metrics") + ".json")
        monitor_file.write_text(json.dumps(monitor_metrics, indent=2), encoding="utf-8")
        for row in benchmarks:
            row.pop("_monitor_scores")
            row.pop("_mc_scores")
            row.pop("_ze_scores")

        print("\n" + "=" * 90)
        print(f"{'Framework / Baseline':<32} | {'Setting':<16} | {'MSE':<7} | {'MAE':<7} | {'Latency':<7} | {'OOD flag %':<10}")
        print("-" * 90)
        for b in benchmarks:
            print(f"{b['Model']:<32} | {b['Setting']:<16} | {b['MSE']:<7.4f} | {b['MAE']:<7.4f} | {b['Mean_Latency_ms']:<5.2f}ms | {b['OOD_Flag_Rate']:<10.1f}")
        print("=" * 90)

        with open(output_file, "w") as f:
            json.dump(benchmarks, f, indent=4)
        print(f"\nEmpirical results saved to {output_file}")
        return benchmarks


if __name__ == "__main__":
    runner = BenchmarkRunner()
    runner.run_full_comparative_benchmark()
