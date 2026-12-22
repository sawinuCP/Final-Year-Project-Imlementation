"""Simple raw-channel shift detector, calibrated without latent representations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from _project_root import setup, limit_batches

setup()

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.evaluation.metrics import binary_detection_metrics


def collect(dataset, injector):
    scores = {name: {"id": [], "shifted": []} for name in ("cue_energy", "cue_difference_energy")}
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    for x, _, _ in limit_batches(loader):
        for setting, shifted in (("id", False), ("shifted", True)):
            observed = injector.inject_shortcut(x, is_ood=shifted)
            cue = observed[..., injector.channel_idx]
            scores["cue_energy"][setting].extend(cue.square().mean(dim=1).tolist())
            scores["cue_difference_energy"][setting].extend(
                (cue - torch.roll(cue, shifts=1, dims=1)).square().mean(dim=1).tolist()
            )
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/raw_detector_comparison.json"))
    args = parser.parse_args()
    dataset = ETTh1Dataset(flag="val")
    quarter, half = len(dataset) // 4, len(dataset) // 2
    gap = dataset.seq_len + dataset.pred_len
    injector = build_shortcut_injector()
    threshold = collect(Subset(dataset, range(quarter)), injector)
    selection = collect(Subset(dataset, range(quarter + gap, half)), injector)
    comparison = collect(Subset(dataset, range(half + gap, len(dataset))), injector)
    rows = {}
    for name in threshold:
        cutoff = float(np.quantile(threshold[name]["id"], 0.95))
        def report(part):
            id_scores, shifted_scores = part[name]["id"], part[name]["shifted"]
            metrics = binary_detection_metrics([0] * len(id_scores) + [1] * len(shifted_scores),
                                               id_scores + shifted_scores)
            return {**metrics, "id_windows": len(id_scores), "shifted_windows": len(shifted_scores),
                    "false_alarm_percent": 100 * float(np.mean(np.asarray(id_scores) > cutoff)),
                    "detection_percent": 100 * float(np.mean(np.asarray(shifted_scores) > cutoff))}
        rows[name] = {"id_95th_threshold": cutoff,
                      "selection": report(selection), "later_validation": report(comparison)}
    selected = max(rows, key=lambda name: rows[name]["selection"]["auroc"])
    result = {"selected_on_separate_validation_segment": selected,
              "sensor_loss": os.environ.get("FYP_SENSOR_LOSS", "0") == "1",
              "shift_mode": os.environ.get("FYP_SHIFT_MODE", "inversion"),
              "cue_mode": os.environ.get("FYP_CUE_MODE", "add"),
              "shift_steps": int(os.environ.get("FYP_CIRCULAR_SHIFT_STEPS", "48")),
              "quick_smoke_only": bool(os.environ.get("FYP_MAX_BATCHES")),
              "scores": rows,
              "note": "Input-only raw detector. Comparison labels are synthetic; selection and later validation are separated. No future target is used."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
