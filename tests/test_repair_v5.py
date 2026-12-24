"""Checks for repair v5 on made-up data. No dataset file is needed."""

import functools
import subprocess
import sys

import pytest
import torch

from src.repair_v5.data import HORIZON, LOOKBACK, TRUSTED, windows
from src.repair_v5.system import RepairSystem, VirtualTarget, damage, observe
from src.repair_v4 import finder as v4_finder


def made_up(n=4000, seed=0):
    rng = torch.Generator().manual_seed(seed)
    t = torch.arange(n).float()[:, None]
    slow = torch.cumsum(0.03 * torch.randn(n, 3, generator=rng), 0)
    x = slow @ torch.randn(3, 7, generator=rng) + torch.sin(2 * torch.pi * t / 24 + torch.arange(7)) + 0.1 * torch.randn(n, 7, generator=rng)
    return (x - x.mean(0)) / x.std(0)


def batch(start=0, stop=4000, stride=8, age=None, data=None):
    data = made_up() if data is None else data
    return windows(data, torch.ones(len(data), dtype=torch.bool), start, stop, stride, age, torch.Generator().manual_seed(1))


@pytest.fixture(scope="module")
def system():
    torch.manual_seed(0)
    rng = torch.Generator().manual_seed(0)
    see = functools.partial(observe, ot_bias=None)
    s = RepairSystem(batch(0, 3000, 2), batch(3000, 3400, 8), see, 6, rng, level=0.0)
    s.finder.calibrate(see(batch(3400, 4000, 8), rng))
    return s


def test_trusted_days_end_before_the_window_and_the_future_is_never_an_input():
    data = torch.arange(3000).float()[:, None].expand(-1, 7).clone()
    b = batch(500, 3000, 50, age=14, data=data)
    assert b.trusted.shape[1] == TRUSTED
    assert (b.trusted[:, -1, 0] == b.now[:, -1, 0] - 14 * 24).all()
    assert (b.trusted[:, -1, 0] < b.now[:, 0, 0]).all()
    assert (b.future[:, 0] == b.now[:, -1, 0] + 1).all() and b.future.shape[1] == HORIZON and b.now.shape[1] == LOOKBACK


def test_a_memory_that_does_not_exist_is_refused():
    with pytest.raises(ValueError):
        batch(200, 3000, 50, age=90)


def test_lost_target_is_zero_now_but_known_in_the_trusted_days():
    b = batch(age=14, start=600)
    x = observe(b, torch.Generator().manual_seed(0), "sign_flip")
    assert (x.now[..., -1] == 0).all() and torch.equal(x.trusted[..., -1], b.trusted[..., -1])


def test_breaking_the_shortcut_never_changes_the_trusted_days():
    b = batch(age=14, start=600)
    a, c = (observe(b, torch.Generator().manual_seed(0), k) for k in (None, "inversion"))
    assert torch.equal(a.trusted, c.trusted) and not torch.equal(a.now, c.now)


def test_practice_damage_touches_one_current_sensor_only():
    b = batch(age=14, start=600)
    r = v4_finder.Relations(b.now)
    out = damage(b, torch.full((len(b),), 2), (r, r), torch.Generator().manual_seed(0))
    same = [k for k in range(7) if k != 2]
    assert torch.allclose(out.now[..., same], b.now[..., same], atol=1e-5) and torch.equal(out.trusted, b.trusted)


def test_a_reader_ignores_its_hidden_sensors():
    b = observe(batch(), torch.Generator().manual_seed(0))
    reader = VirtualTarget(b, [6, 3])
    now = b.now.clone()
    now[..., 3] += 50
    assert torch.equal(reader(b), reader(b.replace(now=now)))


def test_no_answer_changes_when_the_truth_or_the_future_does(system):
    x = observe(batch(age=14, start=3400), torch.Generator().manual_seed(0))
    y = x.replace(truth=x.truth + 9, future=x.future - 9)
    assert torch.equal(system(x)["soft"], system(y)["soft"])


def test_repair_weights_are_probabilities_and_mix_the_forecasts(system):
    r = system(observe(batch(age=14, start=3400), torch.Generator().manual_seed(0), "inversion"))
    p = r["probabilities"]
    assert p.shape[1] == 7 and torch.allclose(p.sum(1), torch.ones(len(p)), atol=1e-5)
    assert torch.allclose(r["soft"], (p[..., None] * r["options"]).sum(1), atol=1e-5)
    assert torch.equal(r["hard"][~r["repaired"]], r["before"][~r["repaired"]])


def test_an_impossible_change_is_less_plausible(system):
    x = observe(batch(age=14, start=3400), torch.Generator().manual_seed(0))
    normal = system.plausible(x)
    k = int(system.readers[0].weight[:-1].abs().argmax())
    now = x.now.clone()
    now[..., k] += 40
    assert (system.plausible(x.replace(now=now))[:, 0] < normal[:, 0]).all()


@pytest.mark.parametrize("station,period", [("station2", "later"), ("Tiantan", "final")])
def test_the_runner_refuses_reserved_data(station, period):
    out = subprocess.run([sys.executable, "scripts/run_repair_v5.py", station, "lost", "1", period], capture_output=True, text=True)
    assert out.returncode != 0 and "reserved" in out.stderr
