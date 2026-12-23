"""One-command v2 research run for local Python or Google Colab.

Examples:
  python scripts/run_v2_experiment.py --phase verify
  python scripts/run_v2_experiment.py --phase all --seed 42
  python scripts/run_v2_experiment.py --phase all --quick  # integration smoke only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from _project_root import setup

ROOT = setup()


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command: list[str], env: dict[str, str], log_path: Path | None = None) -> None:
    print("\n$", " ".join(command), flush=True)
    if log_path is None:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        return
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        if process.wait() != 0:
            raise subprocess.CalledProcessError(process.returncode, command)


def diagnose_shortcut(run_dir: Path) -> dict:
    """Measure, rather than assume, the observed-history cue's usefulness."""
    import numpy as np
    import yaml
    from src.data_engine.dataset_loader import ETTh1Dataset
    from src.data_engine.shortcut_injector import build_shortcut_injector

    with (ROOT / "configs/data/etth1.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)["data"]
    injector = build_shortcut_injector()
    findings = {}
    for flag in ("train", "val"):
        dataset = ETTh1Dataset(
            root_path=cfg["raw_path"], flag=flag,
            size=(cfg["seq_len"], cfg["pred_len"]), features=cfg["features"],
            target=cfg["target_col"], data_url=cfg.get("data_url"),
            split_policy=cfg.get("split_policy", "ett_standard"),
        )
        cue_id, cue_ood, future = [], [], []
        for index in range(0, len(dataset), 16):
            x, y, _ = dataset[index]
            x = x.unsqueeze(0)
            id_view = injector.inject_shortcut(x)
            shifted_view = injector.inject_shortcut(x, is_ood=True)
            if injector.cue_mode == "replace":
                # Window means are invariant to a circular shift; inspect the
                # recent cue segment that a forecaster can actually use.
                cue_id.append(id_view[0, -24:, injector.channel_idx].mean().item())
                cue_ood.append(shifted_view[0, -24:, injector.channel_idx].mean().item())
            else:
                cue_id.append((id_view - x)[0, :, injector.channel_idx].mean().item())
                cue_ood.append((shifted_view - x)[0, :, injector.channel_idx].mean().item())
            future.append(y[:, -1].mean().item())
        findings[flag] = {
            "sampled_windows": len(future),
            "id_cue_future_ot_correlation": float(np.corrcoef(cue_id, future)[0, 1]),
            "ood_cue_future_ot_correlation": float(np.corrcoef(cue_ood, future)[0, 1]),
        }
    (run_dir / "shortcut_diagnostic.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")
    print("Observed-history cue diagnostic:", json.dumps(findings, indent=2), flush=True)
    if abs(findings["train"]["id_cue_future_ot_correlation"]) < 0.5:
        raise RuntimeError("Training cue is not predictive enough for this controlled stress test")
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible v2 experiment entry point")
    parser.add_argument("--phase", choices=("verify", "diagnose", "raw-control", "stress", "train", "routes", "interventions", "cue-diagnostic", "recoverability", "representation-ablation", "research-next", "benchmark", "final-test", "all"), default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="One-epoch integration run; not research evidence")
    parser.add_argument("--sensor-loss", action="store_true", help="Hide OT history after constructing the separate-channel cue")
    parser.add_argument("--shift-mode", choices=("inversion", "frequency_only", "lagged_inversion", "circular_shift"), default="inversion")
    parser.add_argument("--cue-mode", choices=("add", "replace"), default="add")
    parser.add_argument("--shift-steps", type=int, default=48)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/etth1.yaml"),
                        help="Dataset for research-next; other phases retain ETTh1 behavior")
    args = parser.parse_args()

    run_dir = (args.run_dir or ROOT / "runs" / f"v2_seed_{args.seed}").resolve()
    if args.phase != "verify":
        run_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["FYP_SEED"] = str(args.seed)
    env["FYP_CHECKPOINT_DIR"] = str(run_dir / "checkpoints")
    env["FYP_SENSOR_LOSS"] = "1" if args.sensor_loss else "0"
    env["FYP_SHIFT_MODE"] = args.shift_mode
    env["FYP_CUE_MODE"] = args.cue_mode
    env["FYP_CIRCULAR_SHIFT_STEPS"] = str(args.shift_steps)
    env["FYP_DATA_CONFIG"] = str(args.data_config)
    os.environ["FYP_SENSOR_LOSS"] = env["FYP_SENSOR_LOSS"]
    os.environ["FYP_SHIFT_MODE"] = env["FYP_SHIFT_MODE"]
    os.environ["FYP_CUE_MODE"] = env["FYP_CUE_MODE"]
    os.environ["FYP_CIRCULAR_SHIFT_STEPS"] = env["FYP_CIRCULAR_SHIFT_STEPS"]
    if args.quick:
        env.update(FYP_STAGE1_EPOCHS="1", FYP_STAGE2_EPOCHS="1",
                   FYP_BASELINE_EPOCHS="1", FYP_BASELINE_AE_EPOCHS="1", FYP_STRESS_EPOCHS="1",
                   FYP_RECOVERABILITY_EPOCHS="1",
                   FYP_MAX_BATCHES="2")

    import torch

    import yaml
    data_cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))["data"]
    if args.data_config != Path("configs/data/etth1.yaml") and args.phase != "research-next":
        raise ValueError("Custom data config is currently supported only for research-next")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "quick_smoke_only": args.quick,
        "sensor_loss": args.sensor_loss,
        "shift_mode": args.shift_mode,
        "cue_mode": args.cue_mode,
        "shift_steps": args.shift_steps,
        "phase": args.phase,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "data_config": str(args.data_config),
        "config_sha256": sha256_file(args.data_config),
        "shortcut_sha256": sha256_file(ROOT / "configs/shortcuts/sine_hum.yaml"),
        "data_sha256": sha256_file(Path(data_cfg["raw_path"])),
    }
    try:
        manifest["git_commit"] = subprocess.check_output(
            ["git", "-c", f"safe.directory={ROOT}", "rev-parse", "HEAD"],
            cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        manifest["git_commit"] = None

    if args.phase in ("verify", "research-next", "all"):
        run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], env,
            None if args.phase == "verify" else run_dir / "verify.log")
    if args.phase in ("diagnose", "train", "all"):
        diagnose_shortcut(run_dir)
    if args.phase in ("raw-control", "all"):
        run([sys.executable, "scripts/compare_raw_detector.py",
             "--output", str(run_dir / "raw_detector_comparison.json")],
            env, run_dir / "raw_detector_comparison.log")
    if args.phase in ("stress", "all"):
        run([sys.executable, "scripts/probe_shortcut_stress.py",
             "--output", str(run_dir / "shortcut_stress_preflight.json")],
            env, run_dir / "shortcut_stress_preflight.log")
    if args.phase in ("train", "all"):
        for script in ("train_stage1.py", "train_stage2.py", "train_baselines.py"):
            run([sys.executable, f"scripts/{script}"], env, run_dir / f"{script}.log")
    if args.phase in ("routes", "all"):
        run([sys.executable, "scripts/diagnose_projection.py",
             "--checkpoint-dir", env["FYP_CHECKPOINT_DIR"],
             "--output", str(run_dir / "projection_diagnostic.json")],
            env, run_dir / "projection_diagnostic.log")
        run([sys.executable, "scripts/evaluate_latent_routes.py",
             "--checkpoint-dir", env["FYP_CHECKPOINT_DIR"],
             "--output", str(run_dir / "latent_route_probe.json")],
            env, run_dir / "latent_route_probe.log")
        run([sys.executable, "scripts/compare_forecast_routes.py",
             "--checkpoint-dir", env["FYP_CHECKPOINT_DIR"],
             "--output", str(run_dir / "forecast_route_comparison.json")],
            env, run_dir / "forecast_route_comparison.log")
    if args.phase in ("interventions", "all"):
        run([sys.executable, "scripts/compare_interventions.py",
             "--checkpoint-dir", env["FYP_CHECKPOINT_DIR"],
             "--output", str(run_dir / "intervention_comparison.json")],
            env, run_dir / "intervention_comparison.log")
    if args.phase in ("cue-diagnostic", "all"):
        run([sys.executable, "scripts/diagnose_cue_dependence.py",
             "--checkpoint-dir", env["FYP_CHECKPOINT_DIR"],
             "--output", str(run_dir / "cue_dependence.json")],
            env, run_dir / "cue_dependence.log")
        run([sys.executable, "scripts/diagnose_monitor_scores.py",
             "--checkpoint-dir", env["FYP_CHECKPOINT_DIR"],
             "--output", str(run_dir / "monitor_candidates.json")],
            env, run_dir / "monitor_candidates.log")
    if args.phase in ("recoverability", "research-next"):
        run([sys.executable, "scripts/probe_recoverability.py",
             "--output", str(run_dir / "recoverability_probe.json")],
            env, run_dir / "recoverability_probe.log")
    if args.phase in ("representation-ablation", "research-next"):
        run([sys.executable, "scripts/compare_representation_ablations.py",
             "--output", str(run_dir / "representation_ablations.json"),
             "--checkpoint-dir", str(run_dir / "representation_checkpoints")],
            env, run_dir / "representation_ablations.log")
    if args.phase == "research-next" and data_cfg.get("name") == "RedundantSensorControl":
        run([sys.executable, "scripts/diagnose_redundant_information.py",
             "--checkpoint-dir", str(run_dir / "representation_checkpoints"),
             "--data-config", str(args.data_config),
             "--output", str(run_dir / "redundant_information_audit.json")],
            env, run_dir / "redundant_information_audit.log")
    if args.phase in ("benchmark", "final-test", "all"):
        from src.evaluation.benchmark_runner import BenchmarkRunner

        os.environ["FYP_CHECKPOINT_DIR"] = env["FYP_CHECKPOINT_DIR"]
        if args.quick:
            os.environ["FYP_MAX_BATCHES"] = env["FYP_MAX_BATCHES"]
        split = "test" if args.phase == "final-test" else "val"
        runner = BenchmarkRunner(split=split)
        results = runner.run_full_comparative_benchmark(output_file=str(run_dir / f"{split}_results.json"))
        proposed = next(row for row in results if row["Model"] == "CausalTSF-Repair (Proposed)" and row["Setting"] == "OOD (Shifted)")
        no_repair = next(row for row in results if row["Model"] == "CausalTSF-Repair (No Repair)" and row["Setting"] == "OOD (Shifted)")
        proposed_id = next(row for row in results if row["Model"] == "CausalTSF-Repair (Proposed)" and row["Setting"] == "In-Distribution")
        beta_only = next(row for row in results if row["Model"] == "CausalTSF-Repair (Beta Only)" and row["Setting"] == "OOD (Shifted)")
        cue_neutralized = next(row for row in results if row["Model"] == "CausalTSF-Repair (Cue Neutralized)" and row["Setting"] == "OOD (Shifted)")
        robust_fallback = next(row for row in results if row["Model"] == "CausalTSF-Repair (Robust OT Fallback)" and row["Setting"] == "OOD (Shifted)")
        raw_fallback = next((row for row in results if row["Model"] == "Raw Detector + Robust OT Fallback" and row["Setting"] == "OOD (Shifted)"), None)
        raw_projector = next((row for row in results if row["Model"] == "Raw Detector + Shift Projector" and row["Setting"] == "OOD (Shifted)"), None)
        shift_projected = next(row for row in results if "Shift Projector" in row["Model"] and row["Setting"] == "OOD (Shifted)")
        projector_transfer = "Transfer" in shift_projected["Model"]
        erm_ood = next(row for row in results if row["Model"] == "Standard ERM PatchTST" and row["Setting"] == "OOD (Shifted)")
        erm_id = next(row for row in results if row["Model"] == "Standard ERM PatchTST" and row["Setting"] == "In-Distribution")
        mixing_ood = next(row for row in results if row["Model"] == "Channel-mixing ERM control" and row["Setting"] == "OOD (Shifted)")
        mixing_id = next(row for row in results if row["Model"] == "Channel-mixing ERM control" and row["Setting"] == "In-Distribution")
        summary = {
            "smoke_only": args.quick,
            "ood_mse_change_vs_no_repair_percent": 100 * (no_repair["MSE"] - proposed["MSE"]) / no_repair["MSE"],
            "ood_ot_mse_change_vs_no_repair_percent": 100 * (no_repair["OT_MSE"] - proposed["OT_MSE"]) / no_repair["OT_MSE"],
            "beta_only_ood_ot_mse_change_vs_no_repair_percent": 100 * (no_repair["OT_MSE"] - beta_only["OT_MSE"]) / no_repair["OT_MSE"],
            "cue_neutralized_ood_ot_mse_change_vs_no_repair_percent": 100 * (no_repair["OT_MSE"] - cue_neutralized["OT_MSE"]) / no_repair["OT_MSE"],
            "robust_fallback_ood_ot_mse_change_vs_no_repair_percent": 100 * (no_repair["OT_MSE"] - robust_fallback["OT_MSE"]) / no_repair["OT_MSE"],
            "raw_detector_fallback_ood_ot_mse": raw_fallback["OT_MSE"] if raw_fallback else None,
            "raw_detector_projector_ood_ot_mse": raw_projector["OT_MSE"] if raw_projector else None,
            "shift_projector_ood_ot_mse_change_vs_no_repair_percent": 100 * (no_repair["OT_MSE"] - shift_projected["OT_MSE"]) / no_repair["OT_MSE"],
            "shift_projector_transfer": projector_transfer,
            "erm_shift_ot_mse_increase_percent": 100 * (erm_ood["OT_MSE"] - erm_id["OT_MSE"]) / erm_id["OT_MSE"],
            "mixing_erm_shift_ot_mse_increase_percent": 100 * (mixing_ood["OT_MSE"] - mixing_id["OT_MSE"]) / mixing_id["OT_MSE"],
            "ood_flag_rate_percent": proposed["OOD_Flag_Rate"],
            "id_false_alarm_rate_percent": proposed_id["OOD_Flag_Rate"],
            "ood_repair_rate_percent": proposed["Repair_Trigger_Rate"],
            "split": split,
            "monitor_metrics_file": f"{split}_monitor_metrics.json",
            "note": "These rates are per window. A quick run is a wiring check, not a detection study.",
        }
        (run_dir / f"{split}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.phase != "verify":
        # The configured dataset may be a synthetic control or another ETT file.
        # Hash the data actually used by this run, not the default ETTh1 CSV.
        manifest["data_sha256"] = sha256_file(Path(data_cfg["raw_path"]))
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Run artifacts: {run_dir}")


if __name__ == "__main__":
    main()
