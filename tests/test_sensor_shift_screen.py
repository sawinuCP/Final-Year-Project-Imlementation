import pytest
import torch

from scripts.screen_recoverable_sensor_shifts import change_proxy, invert_known_fault


@pytest.mark.parametrize("case", ["gain_half", "offset_plus_half"])
def test_known_sensor_fault_inverse_recovers_observed_proxy(case):
    observed = torch.arange(2 * 12 * 7, dtype=torch.float32).reshape(2, 12, 7) / 10
    shifted = change_proxy(observed, 0, case)
    recovered = invert_known_fault(shifted, 0, case)
    torch.testing.assert_close(recovered, observed)
    assert torch.equal(shifted[..., 1:], observed[..., 1:])
    assert torch.equal(observed, torch.arange(2 * 12 * 7).reshape(2, 12, 7) / 10)


def test_lag_is_explicitly_not_treated_as_invertible():
    with pytest.raises(ValueError, match="No known inverse"):
        invert_known_fault(torch.zeros(1, 12, 7), 0, "lag_six")
