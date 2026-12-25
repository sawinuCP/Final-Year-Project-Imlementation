"""Checks for repair v6 on made-up data. No dataset file is needed."""

import functools

import pytest
import torch

from src.repair_v5.system import observe
from src.repair_v6 import system as v6
from src.repair_v6.system import RepairSystem, lowest_error, unaffected
from test_repair_v5 import batch


@pytest.fixture(scope="module", params=["lost", "noisy"])
def trained(request):
    torch.manual_seed(0)
    rng = torch.Generator().manual_seed(0)
    see = functools.partial(observe, ot_bias=None if request.param == "lost" else 0.3)
    with pytest.MonkeyPatch.context() as quick:                           # one short pass is enough for these checks
        quick.setattr(v6, "train_network", functools.partial(v6.train_network, epochs=1, batch=256))
        return RepairSystem(batch(0, 3000, 2), batch(3000, 3400, 8), see, 6 if request.param == "lost" else 7, rng, folds=(2, 2)), see


def test_weights_find_the_lowest_error_and_stay_valid():
    m = torch.tensor([[[1.0, 0.0], [0.0, 3.0]], [[1.0, 2.0], [2.0, 9.0]]])
    w = lowest_error(m, 3000)
    assert torch.allclose(w[0], torch.tensor([0.75, 0.25]), atol=0.01)      # inverse error, for independent errors
    assert torch.allclose(w[1], torch.tensor([1.0, 0.0]), atol=0.01)        # would be negative without the limit


def test_a_forecast_that_uses_the_broken_sensor_is_never_called_unaffected():
    lost, noisy = unaffected(6), unaffected(7)
    assert lost.shape == (7, 9) and noisy.shape == (8, 11)
    for k in range(1, 7):                                                  # reader j leaves out sensor j - 1
        assert not lost[k, 0] and lost[k, k] and lost[k, 1:7].sum() == 1
        assert not noisy[k, 0] and noisy[k, k] and noisy[k, 1:8].sum() == 1 and noisy[k, 9]
    assert not noisy[7, 9]                                                 # the target alone is no help if the target is broken


def test_plan_never_uses_an_affected_forecast(trained):
    system, _ = trained
    assert (system.plan * ~system.good).max() < 1e-3 and torch.allclose(system.plan.sum(2), torch.ones(3, len(system.good)), atol=1e-4)


def test_same_window_gives_the_same_answer_alone_or_in_a_batch(trained):
    system, see = trained
    x = see(batch(3400, 4000, 16, age=14), torch.Generator().manual_seed(1))
    many, one = system(x), system(x[torch.tensor([2])])
    assert torch.allclose(many["v6"][2], one["v6"][0], atol=1e-3)
    assert torch.allclose(many["weights"].sum(1), torch.ones(len(x)), atol=1e-4) and (many["weights"] >= 0).all()


def test_the_future_and_the_true_level_are_never_used(trained):
    system, see = trained
    x = see(batch(3400, 4000, 16, age=14), torch.Generator().manual_seed(1))
    y = x.replace(future=torch.full_like(x.future, 99.0), truth=torch.full_like(x.truth, 99.0))
    assert torch.equal(system(x)["v6"], system(y)["v6"])
