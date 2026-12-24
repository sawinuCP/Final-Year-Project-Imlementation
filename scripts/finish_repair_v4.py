"""Time version 4 on an idle computer, apply the frozen rules and save the final summary.

Run once all runs in the final folder exist and nothing else is running:
python scripts/finish_repair_v4.py runs/v4_final docs/results/repair_v4_test_summary.json
"""

import functools
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_repair_v4 import timing
from scripts.summarise_repair_v4 import pass_rules, summarise
from src.repair_v3.guard import hide_one
from src.repair_v3.model import StateForecaster
from src.repair_v3.task import observe
from src.repair_v4.data import load_windows
from src.repair_v4.system import repair_forecast

PLACES = {"station1": "later", "station2": "test"}
SEEDS = (42, 100, 2024, 7, 999)


def speed(folder, station):
    """Median ms on one core, on windows with a broken shortcut (so the repair runs)."""
    model = {}
    x = observe(load_windows(station, "val", 8)[0], torch.Generator().manual_seed(0), "inversion")
    for name in ("ordinary", "hidden"):
        net = StateForecaster().eval()
        net.load_state_dict(torch.load(folder / f"{name}.pt", weights_only=True))
        inputs = (x[:1],) if name == "ordinary" else (x[:1], hide_one(torch.zeros(1, dtype=torch.long)))
        model[name] = torch.jit.freeze(torch.jit.trace(net, inputs, check_trace=False))
    finder = torch.load(folder / "finder.pt", weights_only=False)       # our own file
    full = functools.partial(repair_forecast, model["ordinary"], model["hidden"], finder)
    return {"repaired_share": full(x)["repaired"].float().mean().item(), "ordinary": timing(model["ordinary"], x),
            "finder": timing(finder.probabilities, x), "full": timing(full, x)}


def main():
    runs, output = Path(sys.argv[1]), Path(sys.argv[2])
    torch.set_num_threads(1)
    out = {}
    for station, period in PLACES.items():
        name = f"{station}_{period}"
        parts = {case: summarise([runs / f"{name}_{case}_{s}.json" for s in SEEDS]) for case in ("lost", "noisy")}
        with torch.inference_mode():
            speeds = [speed(runs / "ck" / f"{name}_lost_{s}", station) for s in SEEDS]
        added = float(np.median([s["full"] - s["ordinary"] for s in speeds]))
        out[station] = {"period": period, **parts, "idle_speed": speeds, "added_ms": round(added, 2),
                        "rules": pass_rules(parts["lost"], parts["noisy"], added)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=1, default=lambda v: v.item()), encoding="utf-8")
    for station, v in out.items():
        print(station, "added ms", v["added_ms"], v["rules"])


if __name__ == "__main__":
    main()
