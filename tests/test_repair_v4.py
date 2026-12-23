import functools

import torch

from src.repair_v3.guard import hide_one
from src.repair_v3.model import StateForecaster
from src.repair_v3.task import observe
from src.repair_v4.data import PERIODS, load_windows
from src.repair_v4.finder import KINDS, Relations, damage
from src.repair_v4.system import Finder, repair_forecast, vary_levels


def small_finder(ot_bias=None):
    torch.manual_seed(0)
    rng = torch.Generator().manual_seed(0)
    see = functools.partial(observe, ot_bias=ot_bias)
    clean, y = load_windows("station1", "train", 8)
    early, _ = load_windows("station1", "val", 16)
    finder = Finder(clean, early, see, 6 if ot_bias is None else 7, rng, members=2, epochs=2)
    x = see(early, rng)
    return finder.calibrate(x), x, see, early, rng


def test_periods_never_share_rows():
    edges = [PERIODS[k] for k in ("train", "val", "test", "later")]
    assert all(a[1] == b[0] for a, b in zip(edges, edges[1:]))
    x, y = load_windows("station1", "val", 100)
    assert x.shape[1:] == y.shape[1:] == (96, 7)


def test_scaling_uses_training_rows_only():
    x, _ = load_windows("station2", "train", 96)
    assert x.mean((0, 1)).abs().max() < 0.05


def test_damage_changes_only_the_chosen_sensor():
    rng = torch.Generator().manual_seed(1)
    x = torch.randn(64, 96, 7, generator=rng).cumsum(1) / 10
    sensor = torch.randint(7, (64,), generator=rng)
    for kind in KINDS:
        changed = (damage(x, sensor, Relations(x), rng, (kind,)) != x).any(1)
        assert not changed[~hide_one(sensor)].any()
        assert changed[hide_one(sensor)].any()


def test_varied_levels_move_history_and_future_together():
    rng = torch.Generator().manual_seed(2)
    x = torch.ones(8, 96, 7)
    a, b = vary_levels(x, x, rng)
    assert torch.equal(a, b) and not torch.allclose(a, x)


def test_finder_gives_probabilities_and_never_blames_a_lost_sensor():
    finder, x, see, early, rng = small_finder()
    p = finder.probabilities(x)
    assert torch.allclose(p.sum(1), torch.ones(len(p)), atol=1e-5)
    assert (p[:, 7] == 0).all()
    broken = finder.probabilities(see(early, rng, "inversion"))
    assert broken[:, 1].mean() > 2 * p[:, 1].mean() and p[:, 0].mean() > broken[:, 0].mean()   # small, short training


def test_fast_scorers_match_the_trained_ones():
    finder, x, *_ = small_finder(0.3)
    a, s = finder._scale(finder.agreement(x), finder._slow(x))
    with torch.no_grad():
        assert torch.allclose(finder.stacked(a, s), torch.stack([m(a, s) for m in finder.members]), atol=1e-4)


def test_unsure_windows_keep_the_ordinary_forecast():
    finder, x, see, early, rng = small_finder()
    torch.manual_seed(3)
    ordinary, hidden = StateForecaster().eval(), StateForecaster().eval()
    x = torch.cat([x[:20], see(early[:20], rng, "inversion")])
    limit = finder.probabilities(x)[:, 1:].amax(1).median().item()      # so that some windows are repaired and some are not
    out = repair_forecast(ordinary, hidden, finder, x, act_limit=limit)
    kept = ~out["repaired"]
    assert torch.equal(out["after"][kept], out["before"][kept])
    assert kept.any() and out["repaired"].any()
    never = repair_forecast(ordinary, hidden, finder, x, act_limit=1.1)
    assert torch.equal(never["after"], never["before"])


def test_repair_ignores_the_suspect_sensor():
    model = StateForecaster().eval()
    x = torch.randn(4, 96, 7)
    y = x.clone()
    y[..., 2] = 99.0
    hide = hide_one(torch.full((4,), 2))
    assert torch.equal(model(x, hide), model(y, hide))
