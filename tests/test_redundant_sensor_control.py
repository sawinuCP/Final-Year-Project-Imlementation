import numpy as np

from scripts.generate_redundant_sensor_control import generate


def test_control_is_reproducible_and_has_independent_measurement_noise():
    first = generate(length=14_400, seed=2026)
    second = generate(length=14_400, seed=2026)
    assert first.equals(second)
    assert list(first.columns) == ["date", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    assert np.isfinite(first.drop(columns="date").to_numpy()).all()
    assert not np.array_equal(first["OT"].to_numpy(), first["HULL"].to_numpy())
