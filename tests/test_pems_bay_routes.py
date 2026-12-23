import torch

from scripts.run_pems_bay_routes import (
    HORIZON, LOOKBACK, RawForecaster, TwoBranchForecaster,
    route_input, training_view,
)


def test_route_shapes_and_neighbor_independence():
    x = torch.arange(2 * LOOKBACK * 7, dtype=torch.float32).reshape(2, -1)
    other = route_input(x, "neighbor_only", 7)
    changed = x.clone().reshape(2, LOOKBACK, 7)
    changed[:, :, 0] = -999.0
    assert other.shape == (2, LOOKBACK * 6)
    assert torch.equal(other, route_input(changed.reshape(2, -1), "neighbor_only", 7))
    assert RawForecaster(LOOKBACK * 7)(x).shape == (2, HORIZON)
    assert TwoBranchForecaster(7)(x).shape == (2, HORIZON)


def test_target_dropout_only_changes_target_history(monkeypatch):
    x = torch.arange(3 * LOOKBACK * 7, dtype=torch.float32).reshape(3, -1)
    monkeypatch.setattr(torch, "rand", lambda count, device=None: torch.tensor([0.1, 0.9, 0.2]))
    changed = training_view(x, "two_branch_target_dropout", 7).reshape(3, LOOKBACK, 7)
    original = x.reshape(3, LOOKBACK, 7)
    assert torch.all(changed[[0, 2], :, 0] == 0)
    assert torch.equal(changed[1, :, 0], original[1, :, 0])
    assert torch.equal(changed[:, :, 1:], original[:, :, 1:])
    assert torch.equal(x, original.reshape(3, -1))
