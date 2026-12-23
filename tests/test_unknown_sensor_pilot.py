import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "unknown_sensor_pilot", Path(__file__).resolve().parents[1] / "scripts/pilot_unknown_sensor_fault.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


@pytest.mark.parametrize("kind", pilot.FAULTS)
def test_fault_changes_only_the_chosen_sensor(kind):
    rng = torch.Generator().manual_seed(0)
    x = torch.randn(2, 5, pilot.STEPS, pilot.SENSORS)
    before = x.clone()
    sensor = torch.randint(pilot.SENSORS, (2, 5), generator=rng)
    out = pilot.inject(x, kind, sensor, torch.full((2, pilot.SENSORS), 10.0), rng)
    assert torch.equal(x, before)
    changed = (out != x).any(2)
    assert torch.equal(changed, torch.nn.functional.one_hot(sensor, pilot.SENSORS).bool())


def test_windows_separate_past_from_future():
    values = np.arange(60, dtype=float)[:, None].repeat(pilot.SENSORS, 1)
    x, y, _ = pilot.windows(values, np.ones_like(values), 0, 60)
    assert torch.all(x[:, -1, 0] + 1 == y[:, 0, 0])
    assert y.max() == 59


def test_hidden_sensor_values_cannot_affect_masked_forecast():
    model = pilot.GroupMLP(2)
    sensor = torch.full((2, 3), 4)
    a = torch.randn(2, 3, pilot.STEPS, pilot.SENSORS)
    b = a.clone()
    b[..., 4] += 100
    assert torch.equal(model(*pilot.hide(a, sensor)), model(*pilot.hide(b, sensor)))


def test_groups_are_disjoint_and_exclude_explored_target():
    ids = [str(i) for i in range(100)]
    graph = pd.DataFrame([(a, b, abs(int(a) - int(b))) for a in ids for b in ids], columns=["from", "to", "cost"])
    groups = pilot.choose_groups(np.ones((50, 100)), ids, graph, 40, "50")
    flat = [s for g in groups for s in g]
    assert len(groups) == pilot.GROUPS and len(flat) == len(set(flat)) and "50" not in flat
