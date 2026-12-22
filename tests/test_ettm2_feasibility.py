import numpy as np
import pandas as pd

from scripts.screen_ettm2_feasibility import arrays
from src.data_engine.dataset_loader import ETTh1Dataset


def test_minute_ett_split_uses_train_scaler_and_separate_future(tmp_path):
    rows = 57_600
    values = np.arange(rows, dtype=np.float32)
    frame = pd.DataFrame({"date": np.arange(rows), "HUFL": values,
                          "OT": values * 0.5 + 7})
    path = tmp_path / "ETTm2.csv"
    frame.to_csv(path, index=False)
    args = {"root_path": str(path), "size": (96, 96),
            "split_policy": "ett_minute_standard", "target": "OT"}
    train = ETTh1Dataset(flag="train", **args)
    val = ETTh1Dataset(flag="val", **args)
    assert len(train.data_x) == 34_560
    assert len(val.data_x) == 11_616  # 96-step history overlap only
    np.testing.assert_allclose(train.scaler.mean, val.scaler.mean)
    assert val.data_x[96:, val.target_idx].mean() > 1  # validation did not refit scaler
    x, y = arrays(val, range(2), "all")
    changed_x, changed_y = arrays(val, range(2), "all", "target_zero")
    np.testing.assert_array_equal(y, changed_y)
    np.testing.assert_array_equal(x.reshape(2, 24, 2)[..., 0],
                                  changed_x.reshape(2, 24, 2)[..., 0])
    assert np.any(x != changed_x)
    assert y[0, 0] == val.data_y[96, val.target_idx]
    other_x, other_y = arrays(val, range(2), "other_sensors")
    assert other_x.shape[1] == 24  # one non-target sensor in this fixture
    np.testing.assert_array_equal(other_y, y)
