"""CPU feasibility screen for recoverable traffic target-sensor loss.

Select candidate targets and their nearest graph sensors without validation
labels. Fit simple full-input and other-sensor ridge forecasters on training
time only. Select a target on early validation, then audit it on a separated
later validation segment. The chronological test period is never scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


LOOKBACK = HORIZON = 12
ALPHA = 100.0
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.10
MAX_TARGET_MISSING = 0.10
MAX_NEIGHBOR_MISSING = 0.15
MIN_TARGET_STD = 5.0
NEIGHBOR_COUNT = 6
EARLY_PASS_OTHER_TO_CONSTANT = 0.75
EARLY_PASS_OUTAGE_TO_ID = 1.50


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def causal_fill(raw: np.ndarray, train_end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward fill inputs; fallback and scale derive from train only."""
    valid = np.isfinite(raw) & (raw > 0)
    train = np.where(valid[:train_end], raw[:train_end], np.nan)
    mean = np.nanmean(train, axis=0)
    std = np.nanstd(train, axis=0)
    if not np.all(np.isfinite(mean)):
        raise ValueError("A sensor has no valid training measurements")
    std[std < 1e-6] = 1.0
    filled = pd.DataFrame(np.where(valid, raw, np.nan)).ffill().fillna(
        {i: float(value) for i, value in enumerate(mean)}).to_numpy(dtype=np.float32)
    return (filled - mean) / std, mean, std


def windows(values: np.ndarray, raw_target: np.ndarray, target: int, neighbors: list[int],
            first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
    """Forecast starts in [first,last); future labels must all be observed."""
    features, labels = [], []
    channels = [target] + neighbors
    for start in range(max(first, LOOKBACK), last - HORIZON + 1):
        future = raw_target[start:start + HORIZON]
        if not np.all(np.isfinite(future) & (future > 0)):
            continue
        features.append(values[start - LOOKBACK:start, channels].reshape(-1))
        labels.append(values[start:start + HORIZON, target])
    if not features:
        raise ValueError(f"No valid target windows for channel {target}")
    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.float32)


def nearest_neighbors(graph: pd.DataFrame, target: str, candidates: set[str]) -> list[str]:
    edges = graph[(graph["from"] == target) & graph["to"].isin(candidates) &
                  (graph["to"] != target) & np.isfinite(graph["cost"]) & (graph["cost"] > 0)]
    return (edges.groupby("to")["cost"].min().sort_values().head(NEIGHBOR_COUNT).index.tolist())


def score(y: np.ndarray, prediction: np.ndarray, target_std: float) -> dict:
    error = prediction - y
    return {"standardized_mse": float(np.mean(error**2)),
            "speed_mae": float(np.mean(np.abs(error)) * target_std),
            "windows": int(len(y))}


def mask_target_history(features: np.ndarray, channel_count: int) -> np.ndarray:
    """Inputs are flattened time-major, so target entries occur every C values."""
    result = features.copy()
    result[:, ::channel_count] = 0.0
    return result


def fit_and_score(train, early, later, target_std: float) -> tuple[dict, dict | None]:
    train_x, train_y = train
    channel_count = train_x.shape[1] // LOOKBACK
    positions = np.arange(train_x.shape[1]).reshape(LOOKBACK, channel_count)
    other_positions = positions[:, 1:].reshape(-1)
    results = {}
    predictions = {}
    for route, columns in (("full", slice(None)), ("other_sensors", other_positions)):
        model = Ridge(alpha=ALPHA).fit(train_x[:, columns], train_y)
        predictions[route] = {"early": model.predict(early[0][:, columns])}
        if later is not None:
            predictions[route]["later"] = model.predict(later[0][:, columns])
        if route == "full":
            full_model = model
    predictions["full_target_outage"] = {"early": full_model.predict(mask_target_history(early[0], channel_count))}
    if later is not None:
        predictions["full_target_outage"]["later"] = full_model.predict(mask_target_history(later[0], channel_count))
    segments = (("early", early),) if later is None else (("early", early), ("later", later))
    for segment, data in segments:
        y = data[1]
        results[segment] = {route: score(y, pred[segment], target_std)
                            for route, pred in predictions.items()}
        results[segment]["constant_train_mean"] = score(y, np.zeros_like(y), target_std)
    return results["early"], results.get("later")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("data/raw/METR-LA.csv"))
    parser.add_argument("--distances", type=Path, default=Path("data/raw/distances_la_2012.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/metr_la_feasibility.json"))
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--dataset-name", choices=("METR-LA", "PEMS-BAY"), default="METR-LA")
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    sensor_ids = [str(c) for c in frame.columns[1:]]
    raw_all = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    length = len(raw_all)
    train_end = int(length * TRAIN_FRACTION)
    val_end = int(length * (TRAIN_FRACTION + VALIDATION_FRACTION))
    raw = raw_all[:val_end]  # no test observations enter preprocessing or evaluation
    missing_train = np.mean(~np.isfinite(raw[:train_end]) | (raw[:train_end] <= 0), axis=0)
    observed_train = np.where(raw[:train_end] > 0, raw[:train_end], np.nan)
    std_train = np.nanstd(observed_train, axis=0)
    eligible_targets = [i for i in range(len(sensor_ids)) if missing_train[i] <= MAX_TARGET_MISSING
                        and std_train[i] >= MIN_TARGET_STD]
    eligible_neighbors = {sensor_ids[i] for i in range(len(sensor_ids)) if missing_train[i] <= MAX_NEIGHBOR_MISSING}
    if args.dataset_name == "PEMS-BAY":
        # The official Bay distance file has no header, unlike METR-LA.
        graph = pd.read_csv(args.distances, header=None, names=["from", "to", "cost"],
                            dtype={"from": str, "to": str, "cost": float})
    else:
        graph = pd.read_csv(args.distances, dtype={"from": str, "to": str, "cost": float})
    filled, mean, std = causal_fill(raw, train_end)
    early_end = train_end + (val_end - train_end) // 2
    later_start = early_end + LOOKBACK + HORIZON
    candidates = []
    for idx in eligible_targets:
        neighbors = nearest_neighbors(graph, sensor_ids[idx], eligible_neighbors)
        if len(neighbors) < NEIGHBOR_COUNT:
            continue
        candidates.append((idx, [sensor_ids.index(name) for name in neighbors]))
        if len(candidates) >= args.candidates:
            break
    if not candidates:
        raise ValueError("No targets with six eligible graph neighbors")
    rows = []
    for target, neighbors in candidates:
        raw_target = raw[:, target]
        train = windows(filled, raw_target, target, neighbors, LOOKBACK, train_end)
        early = windows(filled, raw_target, target, neighbors, train_end, early_end)
        early_score, _ = fit_and_score(train, early, None, float(std[target]))
        id_mse = early_score["full"]["standardized_mse"]
        outage_mse = early_score["full_target_outage"]["standardized_mse"]
        other_mse = early_score["other_sensors"]["standardized_mse"]
        constant_mse = early_score["constant_train_mean"]["standardized_mse"]
        passes = (other_mse <= EARLY_PASS_OTHER_TO_CONSTANT * constant_mse and
                  outage_mse >= EARLY_PASS_OUTAGE_TO_ID * id_mse and other_mse < outage_mse)
        rows.append({"target": sensor_ids[target], "neighbors": [sensor_ids[n] for n in neighbors],
                     "train_missing_fraction": float(missing_train[target]),
                     "train_speed_std": float(std_train[target]), "early": early_score,
                     "early_passes": bool(passes),
                     "early_rank_ratio": float(other_mse / constant_mse)})
    passing = [row for row in rows if row["early_passes"]]
    selected = min(passing, key=lambda row: row["early_rank_ratio"]) if passing else None
    selected_later = None
    if selected is not None:
        selected_target = sensor_ids.index(selected["target"])
        selected_neighbors = [sensor_ids.index(name) for name in selected["neighbors"]]
        selected_raw = raw[:, selected_target]
        train = windows(filled, selected_raw, selected_target, selected_neighbors, LOOKBACK, train_end)
        early = windows(filled, selected_raw, selected_target, selected_neighbors, train_end, early_end)
        later = windows(filled, selected_raw, selected_target, selected_neighbors, later_start, val_end)
        _, selected_later = fit_and_score(train, early, later, float(std[selected_target]))
    output = {"dataset": args.dataset_name,
              "source": f"https://zenodo.org/records/5146275/files/{args.dataset_name}.csv",
              "csv_sha256": sha256(args.csv), "distances_sha256": sha256(args.distances),
              "rows": length, "sensors": len(sensor_ids), "train_end": train_end,
              "validation_end": val_end, "test_starts": val_end,
              "lookback": LOOKBACK, "horizon": HORIZON, "ridge_alpha": ALPHA,
              "protocol": "70/10/20 chronological; first 8 eligible columns as targets; six nearest graph sensors; zero/nonfinite is missing; causal input forward fill and train-mean fallback; all future labels observed; early validation selection; separated later validation audit; test sealed",
              "early_pass_rule": {"other_to_constant_max": EARLY_PASS_OTHER_TO_CONSTANT,
                                  "outage_to_id_min": EARLY_PASS_OUTAGE_TO_ID},
              "candidates": rows, "selected_target": selected["target"] if selected else None,
              "selected_later": selected_later,
              "note": "Real observations with an artificial target-history outage. This is a recoverability screen, not a test of a distinctive detector, causal intervention or full self-repair method."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"selected_target": output["selected_target"], "selected_later": selected_later,
                      "early_candidates": [(r["target"], r["early_passes"], round(r["early_rank_ratio"], 3)) for r in rows]}, indent=2))


if __name__ == "__main__":
    main()
