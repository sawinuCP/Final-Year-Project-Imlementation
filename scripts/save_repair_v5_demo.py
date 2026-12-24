"""Train and save the version 5 systems that dashboard/repair_v5_app.py shows (seed 1, as in the final test)."""

import functools
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.repair_v5.data import is_air, load
from src.repair_v5.system import RepairSystem, observe

OUT = ROOT / "dashboard" / "repair_v5_models"


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    for station in sys.argv[1:]:
        for case, bias in (("lost", None), ("noisy", 0.3)):
            torch.manual_seed(1)
            rng = torch.Generator().manual_seed(1)
            see = functools.partial(observe, ot_bias=bias)
            clean, val = load(station, "train", 3 if is_air(station) else 2, None, rng), load(station, "val", 1, None, rng)
            cut = len(val) // 4
            system = RepairSystem(clean, val[torch.arange(0, cut, 2)], see, 6 if case == "lost" else 7, rng, level=0.0)
            normal = see(val[torch.arange(cut + 192, len(val), 4)], rng)
            system.finder.calibrate(normal)
            width = torch.where(normal.real, (normal.future - system(normal)["soft"]).abs(), torch.nan).nanquantile(0.9, 0)
            torch.save({"system": system, "width": width}, OUT / f"{station}_{case}.pt")
            print(station, case, "saved", flush=True)


if __name__ == "__main__":
    main()
