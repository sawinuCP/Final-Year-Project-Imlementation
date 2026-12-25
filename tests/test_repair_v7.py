"""Checks for repair v7 on made-up data. No dataset file is needed."""

import functools

import pytest
import torch

from src.repair_v5.system import VirtualTarget, observe
from src.repair_v7 import system as v7
from src.repair_v7.system import Correction, RepairSystem, separate
from test_repair_v5 import batch


@pytest.fixture(scope="module", params=["lost", "noisy"])
def trained(request):
    torch.manual_seed(0)
    rng = torch.Generator().manual_seed(0)
    see = functools.partial(observe, ot_bias=None if request.param == "lost" else 0.3)
    with pytest.MonkeyPatch.context() as quick:                           # one short pass is enough for these checks
        quick.setattr(v7, "train_network", functools.partial(v7.train_network, epochs=1, batch=256))
        return RepairSystem(batch(0, 3000, 2), batch(3000, 3400, 8), see, 6 if request.param == "lost" else 7, rng, folds=(2, 2), mix=0.5), see


def test_error_blocks_share_no_hour_with_the_windows_used_for_fitting():
    step, age = 2, torch.randint(7, 91, (4000,), generator=torch.Generator().manual_seed(0)).float()
    block = torch.arange(1500, 2000)
    used = torch.zeros(12000, dtype=torch.bool)                            # hours, shifted so that no index is negative
    for i in separate(age, step, block).tolist():
        s, end = i * step + 3000, i * step + 3000 + 96 - 24 * int(age[i])
        used[s:s + 192] = True
        used[end - 168:end] = True
    assert not used[3000 + 3000:3000 + 1999 * 2 + 192].any() and used.any()


def test_untrained_network_gives_exactly_the_safe_forecast():
    b = batch(0, 3000, 8)
    safe = VirtualTarget(b, list(range(7)))
    assert torch.allclose(Correction(safe)(b), safe(b), atol=1e-6)


def test_network_correction_does_not_depend_on_level_or_age():
    b = batch(0, 3000, 8)
    net = Correction(lambda x: torch.zeros(len(x), 96)).eval()
    torch.nn.init.normal_(net.net.head.weight)
    moved = b.replace(now=b.now + 5, trusted=b.trusted + 5, age=b.age + 30)
    assert torch.allclose(net(b), net(moved), atol=1e-3)


def test_plan_never_uses_an_affected_forecast(trained):
    system, _ = trained
    assert (system.plan * ~system.good).max() < 1e-3 and torch.allclose(system.plan.sum(2), torch.ones(3, len(system.good)), atol=1e-4)


def test_same_window_gives_the_same_answer_alone_or_in_a_batch(trained):
    system, see = trained
    x = see(batch(3400, 4000, 16, age=14), torch.Generator().manual_seed(1))
    many, one = system(x), system(x[torch.tensor([2])])
    assert torch.allclose(many["v7"][2], one["v7"][0], atol=1e-3)
    assert torch.allclose(many["weights"].sum(1), torch.ones(len(x)), atol=1e-4) and (many["weights"] >= 0).all()


def test_mix_moves_towards_the_plain_average_only_when_a_fault_is_likely(trained):
    system, see = trained
    r = system(see(batch(3400, 4000, 16, age=14), torch.Generator().manual_seed(1)))
    part = 0.5 * (1 - r["probabilities"][:, :1])
    assert torch.allclose(r["v7"], r["weighted"] + part * (r["average"] - r["weighted"]), atol=1e-5)
