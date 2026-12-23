import pytest
import torch

from src.repair_v3.guard import AgreementMonitor, hide_one, repair_forecast
from src.repair_v3.model import StateForecaster
from src.repair_v3.task import CUE, SENSOR_FAULTS, SHORTCUT_BREAKS, TARGET, observe, sensor_fault


def rng():
    return torch.Generator().manual_seed(0)


def linked(n=600):
    """Seven sensors that share one signal."""
    g = rng()
    base = torch.randn(n, 96, 1, generator=g).cumsum(1) / 5
    return base + 0.1 * torch.randn(n, 96, 7, generator=g)


def test_hidden_readings_cannot_reach_the_forecast():
    model = StateForecaster().eval()
    torch.nn.init.normal_(model.head.weight)
    x = torch.randn(4, 96, 7)
    changed = x.clone()
    changed[..., 2] += 50
    hidden = hide_one(torch.full((4,), 2))
    assert torch.equal(model(x, hidden), model(changed, hidden))
    assert not torch.allclose(model(x), model(changed))


@pytest.mark.parametrize("shift", (None,) + SHORTCUT_BREAKS)
def test_task_only_touches_proxy_and_lost_target(shift):
    x = torch.randn(3, 96, 7)
    out = observe(x, rng(), shift)
    assert torch.equal(out[..., 1:TARGET], x[..., 1:TARGET])
    assert out[..., TARGET].eq(0).all()


def test_sign_flip_reverses_the_proxy():
    x = torch.randn(3, 96, 7)
    normal, flipped = observe(x, rng()), observe(x, rng(), "sign_flip")
    assert torch.allclose(normal[..., CUE] - x[..., CUE], x[..., CUE] - flipped[..., CUE], atol=1e-5)


@pytest.mark.parametrize("kind", SENSOR_FAULTS)
def test_fault_changes_only_its_sensor(kind):
    x, sensor = torch.randn(5, 96, 7), torch.tensor([0, 1, 2, 3, 4])
    changed = (sensor_fault(x, kind, sensor, rng()) != x).any(1)
    assert torch.equal(changed, hide_one(sensor))


def test_monitor_finds_a_disagreeing_sensor():
    x = linked()
    monitor = AgreementMonitor().fit(x[:400]).calibrate(x[400:500])
    normal, broken = x[500:], x[500:].clone()
    broken[..., 3] *= -1
    assert (monitor.score(normal) > monitor.limit).float().mean() < 0.2
    assert (monitor.score(broken) > monitor.limit).float().mean() > 0.9
    assert (monitor.suspect(broken) == 3).float().mean() > 0.9


def test_quiet_windows_keep_the_ordinary_forecast():
    x = linked()
    monitor = AgreementMonitor().fit(x[:400]).calibrate(x[400:500])
    plain, state = StateForecaster().eval(), StateForecaster().eval()
    torch.nn.init.normal_(state.head.weight)
    out = repair_forecast(plain, state, monitor, x[500:])
    quiet = ~out["alarm"]
    assert quiet.any() and torch.equal(out["before"][quiet], out["after"][quiet])
