"""Evaluate both raw monitor candidates after calibration, even if gate is off."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from _project_root import setup, limit_batches

setup()

import torch
from torch.utils.data import DataLoader, Subset

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.evaluation.benchmark_runner import summarize_monitor_signal
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage2_forecaster.mc_dropout_engine import AdaptiveMCDropoutEngine
from src.stage2_forecaster.patchtst_module import LatentPatchTST


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(os.environ.get("FYP_CHECKPOINT_DIR", "checkpoints")))
    parser.add_argument("--output", type=Path, default=Path("runs/monitor_candidates.json"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint_dir / "stage1_viae.pt", map_location=device)
    calibration = json.loads((args.checkpoint_dir / "calibration_stats.json").read_text(encoding="utf-8"))
    viae = ActiveVIAE().to(device).eval()
    viae.load_state_dict(checkpoint["viae_state_dict"])
    hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device).eval()
    hypernet.load_state_dict(checkpoint["hypernet_state_dict"])
    forecaster = LatentPatchTST(seq_len=96, pred_len=96, d_inv=16, patch_len=16, stride=8, d_model=64).to(device).eval()
    forecaster.load_state_dict(torch.load(args.checkpoint_dir / "stage2_patchtst.pt", map_location=device))
    mc_engine = AdaptiveMCDropoutEngine(forecaster, s_base=10, s_max=30)
    injector = build_shortcut_injector()
    dataset = ETTh1Dataset(flag="val")
    start = len(dataset) // 2 + dataset.seq_len + dataset.pred_len
    loader = DataLoader(Subset(dataset, range(start, len(dataset))), batch_size=32, shuffle=False)
    scores = {name: {condition: [] for condition in ("id", "shifted")} for name in ("mc", "ze")}
    with torch.no_grad():
        modulation = hypernet(torch.tensor([[1.0]], device=device))
        for batch_index, (x, _, _) in enumerate(limit_batches(loader)):
            for condition, shifted in (("id", False), ("shifted", True)):
                view = injector.inject_shortcut(x.to(device), is_ood=shifted)
                z_inv, _, _, z_e, _, _ = viae.encode(view, modulation, deterministic=True)
                torch.manual_seed(1000 + batch_index)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(1000 + batch_index)
                result = mc_engine.evaluate_uncertainty(z_inv, tau_mc=float("inf"))
                scores["mc"][condition].extend(result["sample_mean_var"].cpu().tolist())
                scores["ze"][condition].extend(z_e.square().mean(dim=(1, 2)).cpu().tolist())
    output = {
        "split": "later_validation",
        "selected_live_signal": calibration["monitor_signal"],
        "calibration_selection_auroc": {"mc": calibration["calibration_auc_mc"], "ze": calibration["calibration_auc_ze"]},
        "candidate_scores": {
            "mc": summarize_monitor_signal(scores["mc"]["id"], scores["mc"]["shifted"], calibration["tau_base"]),
            "ze": summarize_monitor_signal(scores["ze"]["id"], scores["ze"]["shifted"], calibration["tau_ze"]),
        },
        "note": "Offline, always ten MC passes on paired later-validation windows. Threshold rates do not imply the disabled live gate fired. Synthetic shift labels are exploratory.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
