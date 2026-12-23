import torch
import numpy as np
from sklearn.linear_model import Ridge

from scripts.audit_pems_bay_multifault import CASES, apply_case
from scripts.evaluate_pems_reliability_gate import risk_features
from scripts.run_pems_bay_routes import (
    HORIZON, LOOKBACK, RawForecaster, TwoBranchForecaster,
    route_input, training_view,
)
from scripts.replay_pems_stuck_variance_gate import target_history_variance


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


def test_stuck_history_has_zero_variance():
    history = torch.zeros(2, LOOKBACK, 7)
    history[0, :, 0] = torch.arange(LOOKBACK)
    history[1, :, 0] = 3.0
    variance = target_history_variance(history.reshape(2, -1).numpy(), 7)
    assert variance[0] > 0
    assert variance[1] == 0


def test_multifault_cases_change_only_target_and_are_repeatable():
    x = np.arange(3 * LOOKBACK * 7, dtype=np.float32).reshape(3, -1)
    original = x.reshape(3, LOOKBACK, 7)
    for case in CASES:
        changed = apply_case(x, case, 7).reshape(3, LOOKBACK, 7)
        assert np.array_equal(changed[:, :, 1:], original[:, :, 1:])
        assert np.array_equal(changed, apply_case(x, case, 7).reshape(3, LOOKBACK, 7))
    assert np.array_equal(x.reshape(3, LOOKBACK, 7), original)
    assert np.all(apply_case(x, "outage_full", 7).reshape(3, LOOKBACK, 7)[:, :, 0] == 0)


def test_reliability_features_use_history_and_forecasts():
    x = np.arange(4 * LOOKBACK * 7, dtype=np.float32).reshape(4, -1) / 100
    view = x.reshape(4, LOOKBACK, 7)
    other = view[:, :, 1:].reshape(4, -1)
    detector = Ridge(alpha=1).fit(other, view[:, :, 0])
    full = np.zeros((4, HORIZON), dtype=np.float32)
    neighbor = np.ones((4, HORIZON), dtype=np.float32)
    features = risk_features(x, full, neighbor, detector, 7)
    assert features.shape == (4, 8)
    assert np.all(np.isfinite(features))
    assert np.allclose(features[:, 6], 1)
