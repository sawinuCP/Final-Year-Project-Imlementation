"""Check the real-sensor screen's input ordering and causal preprocessing."""

import numpy as np

from scripts.screen_metr_la_feasibility import causal_fill, mask_target_history
from scripts.screen_metr_la_faults import apply_fault


def test_causal_fill_uses_past_value_for_missing_input():
    raw = np.array([[10., 20.], [0., 21.], [12., 0.], [13., 23.]])
    scaled, mean, std = causal_fill(raw, train_end=2)
    recovered = scaled * std + mean
    assert np.allclose(recovered[1], [10., 21.])
    assert np.allclose(recovered[2], [12., 21.])


def test_outage_masks_target_at_every_timestep_not_first_feature_block():
    # Channel-major versus time-major flattening errors can leak target history.
    features = np.arange(21, dtype=np.float32).reshape(1, 21)
    masked = mask_target_history(features, channel_count=7)
    assert np.array_equal(masked[0, ::7], np.zeros(3))
    assert np.array_equal(masked[0, 1::7], features[0, 1::7])
    assert np.array_equal(masked[0, 6::7], features[0, 6::7])


def test_faults_change_only_observed_target_history():
    x = np.arange(12 * 7, dtype=np.float32).reshape(1, -1)
    original = x.reshape(1, 12, 7)
    for kind in ("lag_2_steps", "offset_plus_5_mph", "stuck_at_first"):
        changed = apply_fault(x, kind, target_std=10.0, channels=7).reshape(1, 12, 7)
        assert np.array_equal(changed[..., 1:], original[..., 1:])
        assert not np.array_equal(changed[..., 0], original[..., 0])
