"""Fixed validation screen for recoverable proxy-sensor faults on saved models.

This is a development screen, not a held-out benchmark. The gain and offset
faults have exact known inverses; the short lag does not. All inputs are built
from observed history only. No shift magnitude is selected from these scores.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from _project_root import setup
except ModuleNotFoundError:
    from scripts._project_root import setup

setup()

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data_engine.dataset_loader import ETTh1Dataset
from src.data_engine.shortcut_injector import build_shortcut_injector
from src.stage1_state_constructor.hypernetwork import HypernetworkController
from src.stage1_state_constructor.viae_module import ActiveVIAE
from src.stage2_forecaster.patchtst_module import LatentPatchTST
from src.stage3_causal_guard.nullspace_patcher import NullSpacePatcher


CASES = ("id", "gain_half", "offset_plus_half", "lag_six")


def change_proxy(observed, channel, case):
    view = observed.clone()
    cue = view[..., channel].clone()
    if case == "gain_half":
        view[..., channel] = 0.5 * cue
    elif case == "offset_plus_half":
        view[..., channel] = cue + 0.5
    elif case == "lag_six":
        view[..., channel] = torch.cat((cue[:, :1].expand(-1, 6), cue[:, :-6]), dim=1)
    elif case != "id":
        raise ValueError(case)
    return view


def invert_known_fault(observed, channel, case):
    """Undo only the two exactly invertible, specified sensor faults."""
    view = observed.clone()
    if case == "gain_half":
        view[..., channel] *= 2.0
    elif case == "offset_plus_half":
        view[..., channel] -= 0.5
    else:
        raise ValueError(f"No known inverse for {case}")
    return view


def cue_features(view, channel):
    cue = view[..., channel]
    diff = cue[:, 1:] - cue[:, :-1]
    return torch.stack((cue.mean(dim=1), cue.square().mean(dim=1),
                        diff.square().mean(dim=1)), dim=1)


def forecast(viae, hypernet, forecaster, view, projector=None):
    modulation = hypernet(torch.tensor([[1.0]], device=view.device))
    latent = viae.encode(view, modulation, deterministic=True)[0]
    predicted = forecaster(latent)
    if projector is not None:
        predicted = predicted @ projector
    return viae.decode(predicted, None)[..., -1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/sensor_shift_screen.json"))
    args = parser.parse_args()
    if os.environ.get("FYP_SENSOR_LOSS") != "1" or os.environ.get("FYP_CUE_MODE") != "replace":
        raise ValueError("Use FYP_SENSOR_LOSS=1 and FYP_CUE_MODE=replace")
    injector = build_shortcut_injector()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = ETTh1Dataset(flag="train")
    val = ETTh1Dataset(flag="val")
    gap = val.seq_len + val.pred_len
    quarter, half = len(val) // 4, len(val) // 2
    calibration = DataLoader(Subset(val, range(quarter)), batch_size=32)
    evaluation = DataLoader(Subset(val, range(half + gap, len(val))), batch_size=32)
    fit_loader = DataLoader(Subset(train, range(0, len(train), 16)), batch_size=32)

    # Estimate normal raw-feature scale on train; set one gate threshold on the
    # first validation quarter. The later evaluation remains separate.
    train_features = []
    with torch.no_grad():
        for x, _, _ in fit_loader:
            train_features.append(cue_features(injector.inject_shortcut(x), injector.channel_idx))
    train_features = torch.cat(train_features)
    centre = train_features.mean(dim=0).to(device)
    scale = train_features.std(dim=0).clamp_min(1e-5).to(device)

    def raw_score(view):
        return ((cue_features(view, injector.channel_idx) - centre) / scale).abs().amax(dim=1)

    early_scores = []
    with torch.no_grad():
        for x, _, _ in calibration:
            early_scores.extend(raw_score(injector.inject_shortcut(x.to(device))).cpu().tolist())
    threshold = float(np.quantile(early_scores, 0.95))
    results = {}
    for checkpoint in args.checkpoints:
        record = torch.load(checkpoint, map_location=device, weights_only=True)
        if record["variant"] != "current":
            raise ValueError(f"Expected current representation: {checkpoint}")
        viae = ActiveVIAE(projection_mode=record["projection_mode"]).to(device).eval()
        viae.load_state_dict(record["viae"])
        hypernet = HypernetworkController(modulation_dims=[64], hidden_dim=64).to(device).eval()
        hypernet.load_state_dict(record["hypernet"])
        forecaster = LatentPatchTST(seq_len=96, pred_len=96, d_inv=16, patch_len=16,
                                    stride=8, d_model=64, dropout=0.15).to(device).eval()
        forecaster.load_state_dict(record["forecaster"])
        # Existing inversion-family projector, fitted only from training pairs.
        injector.shift_mode = "inversion"
        id_states, inverted_states = [], []
        with torch.no_grad():
            for x, _, _ in fit_loader:
                x = x.to(device)
                modulation = hypernet(torch.tensor([[1.0]], device=device))
                for shifted, bucket in ((False, id_states), (True, inverted_states)):
                    view = injector.inject_shortcut(x, is_ood=shifted)
                    z = viae.encode(view, modulation, deterministic=True)[0]
                    bucket.append(forecaster(z).cpu())
        projector = NullSpacePatcher().fit_from_interventions(
            torch.cat(id_states), torch.cat(inverted_states), rank=1).to(device)
        NullSpacePatcher.validate_projection(projector)

        case_results = {}
        with torch.no_grad():
            for case in CASES:
                squared = {name: 0.0 for name in ("base", "inversion_projector", "cue_zero",
                                                      "raw_gate_cue_zero", "known_inverse")}
                flags = count = 0
                for x, y, _ in evaluation:
                    x, target = x.to(device), y.to(device)[..., -1]
                    normal = injector.inject_shortcut(x)
                    observed = change_proxy(normal, injector.channel_idx, case)
                    alarm = raw_score(observed) > threshold
                    flags += int(alarm.sum())
                    count += x.shape[0]
                    base = forecast(viae, hypernet, forecaster, observed)
                    projected = forecast(viae, hypernet, forecaster, observed, projector)
                    zero = observed.clone()
                    zero[..., injector.channel_idx] = 0
                    neutralized = forecast(viae, hypernet, forecaster, zero)
                    gated = torch.where(alarm[:, None], neutralized, base)
                    candidates = {"base": base, "inversion_projector": projected,
                                  "cue_zero": neutralized, "raw_gate_cue_zero": gated}
                    if case in ("gain_half", "offset_plus_half"):
                        # A recoverability check with the transformation supplied
                        # to the evaluator; it is not a deployable method.
                        restored = invert_known_fault(observed, injector.channel_idx, case)
                        candidates["known_inverse"] = forecast(viae, hypernet, forecaster, restored)
                    for name, prediction in candidates.items():
                        squared[name] += (prediction - target).square().sum().item()
                case_results[case] = {"windows": count, "raw_flag_percent": 100 * flags / count,
                                      **{name + "_ot_mse": value / (count * val.pred_len)
                                         for name, value in squared.items()
                                         if name != "known_inverse" or case in ("gain_half", "offset_plus_half")}}
        results[checkpoint.as_posix()] = case_results
    output = {"split": "later ETTh1 validation after lookback+horizon gap",
              "protocol": "fixed gain 0.5, offset +0.5 standardized units, six-step lag; no shift tuning",
              "raw_gate": "max absolute standardized cue mean, energy, and first-difference energy; train statistics, early-validation 95th threshold",
              "threshold": threshold, "results": results,
              "note": "Development screen on synthetic replacement proxy. The known inverse is a recoverability upper bound, not a deployable detector. Projector fitted to inversion, not these faults. No causal or independent-dataset claim."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
