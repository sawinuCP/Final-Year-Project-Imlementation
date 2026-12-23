"""Fixed PEMS-BAY forecast-route study on the selected real-sensor fault.

This is a signal-preserving, target-focused forecast comparison. It does not
identify causal factors or implement the original project's live repair gate.
The later validation audit is scored once per early-selected epoch; test is sealed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from screen_metr_la_faults import apply_fault
    from screen_metr_la_feasibility import (
        HORIZON, LOOKBACK, TRAIN_FRACTION, VALIDATION_FRACTION,
        causal_fill, mask_target_history, score, sha256, windows,
    )
except ModuleNotFoundError:
    from scripts.screen_metr_la_faults import apply_fault
    from scripts.screen_metr_la_feasibility import (
        HORIZON, LOOKBACK, TRAIN_FRACTION, VALIDATION_FRACTION,
        causal_fill, mask_target_history, score, sha256, windows,
    )


ROUTES = ("raw_full", "raw_target_dropout", "neighbor_only",
          "two_branch", "two_branch_target_dropout")
TARGET_DROPOUT_PROBABILITY = 0.5
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5


class RawForecaster(nn.Module):
    def __init__(self, inputs: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, HORIZON))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return self.net(history)


class TwoBranchForecaster(nn.Module):
    """Target and neighbor features fuse before one clean-target decoder."""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.target_encoder = nn.Sequential(nn.Linear(LOOKBACK, 32), nn.ReLU())
        self.neighbor_encoder = nn.Sequential(
            nn.Linear(LOOKBACK * (channels - 1), 64), nn.ReLU())
        self.clean_target_head = nn.Sequential(
            nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, HORIZON))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        view = history.reshape(-1, LOOKBACK, self.channels)
        target = self.target_encoder(view[:, :, 0])
        neighbors = self.neighbor_encoder(view[:, :, 1:].reshape(len(view), -1))
        return self.clean_target_head(torch.cat((target, neighbors), dim=-1))


def route_input(x: torch.Tensor, route: str, channels: int) -> torch.Tensor:
    if route == "neighbor_only":
        return x.reshape(-1, LOOKBACK, channels)[:, :, 1:].reshape(len(x), -1)
    return x


def training_view(x: torch.Tensor, route: str, channels: int) -> torch.Tensor:
    if route.endswith("target_dropout"):
        x = x.clone().reshape(-1, LOOKBACK, channels)
        dropped = torch.rand(len(x), device=x.device) < TARGET_DROPOUT_PROBABILITY
        x[dropped, :, 0] = 0.0  # train-standardized target mean
        return x.reshape(len(x), -1)
    return x


def model_for(route: str, channels: int) -> nn.Module:
    if route.startswith("two_branch"):
        return TwoBranchForecaster(channels)
    return RawForecaster(LOOKBACK * (channels - 1 if route == "neighbor_only" else channels))


def predict(model: nn.Module, x: np.ndarray, route: str, channels: int,
            device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            tensor = torch.from_numpy(x[start:start + batch_size]).to(device)
            result.append(model(route_input(tensor, route, channels)).cpu().numpy())
    return np.concatenate(result)


def evaluate(model: nn.Module, x: np.ndarray, y: np.ndarray, route: str,
             channels: int, target_std: float, device: torch.device,
             batch_size: int, fault: str) -> dict:
    full_fault = apply_fault(x, fault, target_std, channels)
    outage = mask_target_history(x, channels)
    return {case: score(y, predict(model, view, route, channels, device, batch_size), target_std)
            for case, view in (("normal", x), ("stuck_fault", full_fault),
                               ("target_outage", outage))}


def load_fixed_task(csv: Path, feasibility: Path, fault_screen: Path):
    feasible = json.loads(feasibility.read_text(encoding="utf-8"))
    screened = json.loads(fault_screen.read_text(encoding="utf-8"))
    if (feasible.get("dataset") != "PEMS-BAY" or feasible.get("selected_target") != "400069"
            or screened.get("selected_fault") != "stuck_at_first"
            or screened.get("selected_later_damage_passes") is not True
            or screened.get("target") != feasible["selected_target"]
            or screened.get("neighbors") != next(row["neighbors"] for row in feasible["candidates"]
                                               if row["target"] == feasible["selected_target"])
            or feasible.get("csv_sha256") != sha256(csv)
            or screened.get("source_csv_sha256") != feasible["csv_sha256"]):
        raise ValueError("Expected the fixed, passing PEMS-BAY screen and matching CSV")
    frame = pd.read_csv(csv)
    sensor_ids = [str(c) for c in frame.columns[1:]]
    selected = next(row for row in feasible["candidates"]
                    if row["target"] == feasible["selected_target"])
    target = sensor_ids.index(selected["target"])
    neighbors = [sensor_ids.index(name) for name in selected["neighbors"]]
    raw_all = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    train_end = int(len(raw_all) * TRAIN_FRACTION)
    val_end = int(len(raw_all) * (TRAIN_FRACTION + VALIDATION_FRACTION))
    if train_end != feasible["train_end"] or val_end != feasible["validation_end"]:
        raise ValueError("Source split differs from the fixed feasibility screen")
    raw = raw_all[:val_end]
    scaled, _, std = causal_fill(raw, train_end)
    early_end = train_end + (val_end - train_end) // 2
    later_start = early_end + LOOKBACK + HORIZON
    groups = {
        "train": windows(scaled, raw[:, target], target, neighbors, LOOKBACK, train_end),
        "early": windows(scaled, raw[:, target], target, neighbors, train_end, early_end),
        "later": windows(scaled, raw[:, target], target, neighbors, later_start, val_end),
    }
    return groups, float(std[target]), selected, feasible, screened


def train_route(route: str, groups, channels: int, target_std: float, seed: int,
                epochs: int, device: torch.device, quick: bool):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = model_for(route, channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    x_train, y_train = groups["train"]
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
                        batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best = float("inf")
    chosen = None
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_index, (x, y) in enumerate(loader):
            if quick and batch_index >= 2:
                break
            x, y = x.to(device), y.to(device)
            view = route_input(training_view(x, route, channels), route, channels)
            loss = nn.functional.mse_loss(model(view), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        early_x, early_y = groups["early"]
        if quick:
            early_x, early_y = early_x[:BATCH_SIZE], early_y[:BATCH_SIZE]
        early_scores = evaluate(model, early_x, early_y, route, channels, target_std,
                                device, BATCH_SIZE, "stuck_at_first")
        objective = 0.5 * (early_scores["normal"]["standardized_mse"] +
                           early_scores["stuck_fault"]["standardized_mse"])
        print(f"{route} seed {seed} epoch {epoch}/{epochs}: early balanced MSE {objective:.5f}", flush=True)
        if objective < best:
            best, chosen = objective, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    later_x, later_y = groups["later"]
    if quick:
        later_x, later_y = later_x[:BATCH_SIZE], later_y[:BATCH_SIZE]
    later_scores = evaluate(model, later_x, later_y, route, channels, target_std,
                            device, BATCH_SIZE, "stuck_at_first")
    return model, {"selected_epoch": chosen, "early_balanced_mse": best,
                   "later": later_scores,
                   "parameters": sum(p.numel() for p in model.parameters())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("data/raw/PEMS-BAY.csv"))
    parser.add_argument("--feasibility", type=Path, default=Path("runs/pems_bay_feasibility.json"))
    parser.add_argument("--fault-screen", type=Path, default=Path("runs/pems_bay_fault_screen.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/pems_bay_routes"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--quick", action="store_true", help="One epoch, two train batches; wiring only")
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    groups, target_std, selected, feasible, screened = load_fixed_task(
        args.csv, args.feasibility, args.fault_screen)
    channels = 1 + len(selected["neighbors"])
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {"dataset": "PEMS-BAY", "target": selected["target"],
               "neighbors": selected["neighbors"], "fault": "stuck_at_first",
               "seed": args.seed, "quick_smoke_only": args.quick,
               "epochs_requested": args.epochs, "epochs_run": 1 if args.quick else args.epochs,
               "device": str(device), "source_csv_sha256": feasible["csv_sha256"],
               "feasibility_sha256": hashlib.sha256(args.feasibility.read_bytes()).hexdigest(),
               "fault_screen_sha256": hashlib.sha256(args.fault_screen.read_bytes()).hexdigest(),
               "split": "70/10/20 chronological; early validation epoch selection; later validation audit after 24-step gap; test sealed",
               "epoch_objective": "equal-weight average of early normal and stuck-fault standardized MSE",
               "target_dropout_probability": TARGET_DROPOUT_PROBABILITY,
               "training": {"batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
                            "weight_decay": WEIGHT_DECAY},
               "windows": {key: len(value[0]) for key, value in groups.items()},
               "ridge_controls_later": screened["selected_later"],
               "routes": {},
               "note": "Forecast-route development study on one early-selected target and artificial fault; no causal identification, live gate, or test-period result. Two-branch features are target/neighbor branches, not proven invariant/environment factors."}
    for route in ROUTES:
        model, row = train_route(route, groups, channels, target_std, args.seed,
                                 1 if args.quick else args.epochs, device, args.quick)
        results["routes"][route] = row
        torch.save({"route": route, "seed": args.seed, "model": model.cpu().state_dict(),
                    "selected_epoch": row["selected_epoch"],
                    "source_csv_sha256": feasible["csv_sha256"]},
                   args.output_dir / f"{route}.pt")
        print(f"{route}: later normal={row['later']['normal']['standardized_mse']:.5f} "
              f"stuck={row['later']['stuck_fault']['standardized_mse']:.5f}", flush=True)
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
